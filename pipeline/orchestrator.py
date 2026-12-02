"""LangGraph research-paper QA with conditional routing and bounded retrieval."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict, TypeVar

from langgraph.graph import END, START, StateGraph

from pipeline.checkpoints import (
    CheckpointConflict,
    ExecutionInterrupted,
    execution_fingerprint,
    session_fingerprint,
)
from pipeline.citations import format_references
from pipeline.client import NativeProviderClient
from pipeline.discovery import select_papers
from pipeline.memory import MEMORY_MODES, ResearchMemory
from pipeline.stages import (
    CompletionClient,
    EvidenceRefiner,
    GenerateStage,
    GuardrailsStage,
    MemoryStage,
    NLUStage,
    ReflectStage,
    RerankStage,
    RetrievalAttempt,
    RetrieveStage,
    _reflect_refusal,
    guardrail_intent,
    question_context,
)
from pipeline.state import AgentState
from pipeline.trace import Timer, TurnTrace
from pipeline.usage import summarize_usage
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.literature import (
    ArxivSearch,
    LiteratureSearchError,
    discovery_sort,
    paper_key,
)

STAGE_NAMES = (
    "Guardrails",
    "NLU",
    "Retrieve",
    "Rerank",
    "Reflect",
    "Generate",
    "Memory",
)
T = TypeVar("T")


def _nlu_fallback(user_message: str, *, intent: str, reason: str) -> dict[str, Any]:
    return {
        "intent": intent,
        "standalone_query": user_message.strip() or "clarify request",
        "resolved_references": [],
        "needs_retrieval": False,
        "reason": reason,
        "constraints": [],
        "comparison_targets": [],
        "source": "safe_fallback",
    }


def _reflect_route(intent: str, reason: str) -> dict[str, Any]:
    action = {
        "meta": "answer",
        "clarification": "clarify",
        "out_of_scope": "refuse",
    }.get(intent, "refuse")
    return {
        "sufficient": action == "answer",
        "action": action,
        "missing_information": "" if action == "answer" else reason,
        "rewritten_query": "",
        "reason": reason,
        "source": "deterministic_route",
    }


@dataclass
class PipelineResult:
    """User-visible result plus the evidence and trace that produced it."""

    answer: str
    citations: list[str]
    intent: str
    action: str
    evidence: list[dict[str, Any]]
    trace: TurnTrace
    references: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": list(self.citations),
            "intent": self.intent,
            "action": self.action,
            "evidence": [dict(item) for item in self.evidence],
            "trace": self.trace.to_dict(),
            "references": self.references,
            "usage": self.usage,
        }


class ResearchGraphState(TypedDict, total=False):
    """Per-invocation channels; persisted sessions are committed only after END."""

    user_message: str
    history: list[dict[str, Any]]
    turn_number: int
    trace: TurnTrace
    memory: ResearchMemory
    memory_context: dict[str, Any]
    memory_error: str | None
    guard: dict[str, Any]
    nlu: dict[str, Any]
    route: Literal["guard", "direct", "unsupported", "discovery", "refinement"]
    catalogue: list[dict[str, Any]] | None
    discovery_search: dict[str, Any]
    current_query: str
    current_sparse: str | None
    attempt: int
    candidates: list[dict[str, Any]]
    attempt_evidence: list[dict[str, Any]]
    collected_candidates: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    attempts: list[RetrievalAttempt]
    reflection: dict[str, Any]
    retrieval_failed: bool
    generated: dict[str, Any]
    final_action: str
    memory_value: dict[str, Any]
    checkpoint_fingerprint: str
    base_session_fingerprint: str
    graph_usage_calls: list[dict[str, Any]]
    graph_input_tokens: int
    graph_output_tokens: int
    execution_id: str | None


class ResearchPipeline:
    """Run one research turn and commit a coherent update to ``AgentState``."""

    def __init__(
        self,
        config: Mapping[str, Any] | RetrievalConfig | None = None,
        *,
        client: CompletionClient | None = None,
        searcher: Any | None = None,
        literature: Any | None = None,
        paper_importer: Callable | None = None,
        checkpointer: Any | None = None,
        interrupt_after: list[str] | None = None,
    ):
        self.runtime_config = dict(config or {}) if isinstance(config, Mapping) else {}
        self.config = (
            config
            if isinstance(config, RetrievalConfig)
            else RetrievalConfig.from_mapping(config)
        )
        self.client = client
        self.online_enabled = self.runtime_config.get("online_enabled", False) is True
        self.literature = literature or ArxivSearch()
        self.paper_importer = paper_importer
        self.searcher = (
            searcher if searcher is not None else HybridSearcher(self.config)
        )
        retrieve = RetrieveStage(self.searcher)
        rerank = RerankStage(self.searcher)
        reflect = ReflectStage(client)
        self.guardrails = GuardrailsStage(client)
        self.nlu = NLUStage(client)
        self.refiner = EvidenceRefiner(
            retrieve,
            rerank,
            reflect,
            top_k=self.config.result_top_k,
            max_second_retrievals=self.config.max_second_retrievals,
        )
        self.generate = GenerateStage(client)
        self.memory_stage = MemoryStage(client)
        self.on_event = None
        self.checkpointer = checkpointer
        self.interrupt_after = interrupt_after
        self.graph = self._build_graph()

    def enable_checkpoints(self, saver) -> None:
        self.checkpointer = saver
        self.graph = self._build_graph()

    def _durable_node(self, operation):
        def execute(value):
            # Node operations mutate dataclasses. Give each boundary independent
            # objects so asynchronous persistence cannot observe the next node's edits.
            value = deepcopy(value)
            start = len(getattr(self.client, "usage_calls", []))
            before = (int(getattr(self.client, "input_tokens", 0) or 0),
                      int(getattr(self.client, "output_tokens", 0) or 0))
            update = operation(value)
            calls = deepcopy(getattr(self.client, "usage_calls", [])[start:])
            return {**update, "trace": value["trace"], "memory": value["memory"],
                    "graph_usage_calls": value.get("graph_usage_calls", []) + calls,
                    "graph_input_tokens": value.get("graph_input_tokens", 0) + max(
                        0, int(getattr(self.client, "input_tokens", 0) or 0) - before[0]),
                    "graph_output_tokens": value.get("graph_output_tokens", 0) + max(
                        0, int(getattr(self.client, "output_tokens", 0) or 0) - before[1])}
        return execute

    def set_event_handler(self, handler: Callable[[dict[str, Any]], None]) -> None:
        """Send public progress and answer deltas to an optional UI subscriber."""
        self.on_event = handler
        self.refiner.on_event = handler
        if isinstance(self.client, NativeProviderClient):
            self.client.on_event = handler

    def _question_context(self, user_message, history, nlu, memory):
        # Active focus contains only the latest papers. The corpus registry resolves
        # older paper IDs still retained in historical facts and summaries.
        titles = {}
        if nlu.get("intent") == "follow_up" and self.config.papers_meta_path.exists():
            titles = {
                paper["paper_id"]: paper["title"]
                for line in self.config.papers_meta_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
                for paper in [json.loads(line)]
            }
        return question_context(
            user_message, history, nlu=nlu, memory=memory, paper_titles=titles
        )

    def _emit(self, kind, **data):
        if self.on_event is not None:
            self.on_event({"type": kind, **data})

    @classmethod
    def with_native_provider(
        cls,
        config: Mapping[str, Any],
        *,
        searcher: Any | None = None,
    ) -> ResearchPipeline:
        """Build the LangGraph pipeline against the configured model provider."""
        return cls(config, client=NativeProviderClient(config), searcher=searcher)

    def _execute(
        self,
        trace: TurnTrace,
        name: str,
        stage_input: Any,
        operation: Callable[[], T],
        fallback: T,
        **metadata: Any,
    ) -> T:
        messages = {
            "Guardrails": "正在理解问题范围",
            "NLU": "正在整理问题和上下文",
            "Generate": "正在组织回答",
            "Memory": "正在更新会话记忆",
        }
        if name in messages:
            self._emit("progress", message=messages[name])
        timer = Timer()
        try:
            with timer:
                output = operation()
        except Exception as exc:  # noqa: BLE001 - stage boundary must degrade safely
            error = f"{type(exc).__name__}: {exc}"
            trace.record(
                name,
                stage_input,
                fallback,
                timer.elapsed_ms,
                status="error",
                error=error,
                started_at=timer.started_at,
                ended_at=timer.ended_at,
                **metadata,
            )
            return fallback
        status = (
            "degraded"
            if isinstance(output, Mapping)
            and (
                output.get("source") == "safe_fallback"
                or output.get("fallback") is True
            )
            else "ok"
        )
        trace.record(
            name,
            stage_input,
            output,
            timer.elapsed_ms,
            status=status,
            started_at=timer.started_at,
            ended_at=timer.ended_at,
            **metadata,
        )
        return output

    def _build_graph(self):
        builder = StateGraph(ResearchGraphState)
        for name in STAGE_NAMES:
            operation = getattr(self, f"_{name.lower()}_node")
            builder.add_node(name, self._durable_node(operation) if self.checkpointer else operation)
        builder.add_edge(START, "Guardrails")
        builder.add_conditional_edges(
            "Guardrails", self._after_guardrails, {"nlu": "NLU", "generate": "Generate"}
        )
        builder.add_conditional_edges(
            "NLU", self._after_nlu, {"retrieve": "Retrieve", "reflect": "Reflect"}
        )
        builder.add_conditional_edges(
            "Retrieve",
            self._after_retrieve,
            {"rerank": "Rerank", "reflect": "Reflect", "generate": "Generate"},
        )
        builder.add_conditional_edges(
            "Rerank", self._after_rerank, {"reflect": "Reflect", "generate": "Generate"}
        )
        builder.add_conditional_edges(
            "Reflect",
            self._after_reflect,
            {"retrieve": "Retrieve", "generate": "Generate"},
        )
        builder.add_edge("Generate", "Memory")
        builder.add_edge("Memory", END)
        return builder.compile(name="PaperAgent", checkpointer=self.checkpointer,
                               interrupt_after=self.interrupt_after)

    @staticmethod
    def _after_guardrails(value: ResearchGraphState) -> str:
        return "generate" if value["route"] == "guard" else "nlu"

    @staticmethod
    def _after_nlu(value: ResearchGraphState) -> str:
        return (
            "retrieve" if value["route"] in {"refinement", "discovery"} else "reflect"
        )

    @staticmethod
    def _after_retrieve(value: ResearchGraphState) -> str:
        if value["route"] == "discovery":
            return "generate" if value.get("retrieval_failed") else "reflect"
        return "generate" if value["retrieval_failed"] else "rerank"

    @staticmethod
    def _after_rerank(value: ResearchGraphState) -> str:
        return "generate" if value["retrieval_failed"] else "reflect"

    def _after_reflect(self, value: ResearchGraphState) -> str:
        # The edge enforces the budget independently of model or custom stage output.
        if (
            value["route"] == "refinement"
            and value["reflection"]["action"] == "retrieve_again"
            and value["attempt"] <= self.refiner.max_second_retrievals
        ):
            return "retrieve"
        return "generate"

    def _guardrails_node(self, value: ResearchGraphState) -> dict[str, Any]:
        trace, user_message = value["trace"], value["user_message"]
        guard = self._execute(
            trace,
            "Guardrails",
            {"user_message": user_message, "memory": value["memory_context"]},
            lambda: self.guardrails.run(
                user_message, value["memory_context"], value["history"]
            ),
            {
                "action": "clarify",
                "reason": "Guardrails failed before producing a safe decision",
                "source": "safe_fallback",
            },
        )
        intent = guardrail_intent(guard)
        if intent is None:
            return {"guard": guard, "route": "direct"}
        nlu = _nlu_fallback(user_message, intent=intent, reason=guard["reason"])
        if guard.get("assistant_request"):
            nlu.update(
                assistant_request=guard["assistant_request"], source="guardrails"
            )
        for name in ("NLU", "Retrieve", "Rerank", "Reflect"):
            trace.skip(name, f"Guardrails routed request to {guard['action']}")
        return {
            "guard": guard,
            "route": "guard",
            "nlu": nlu,
            "reflection": _reflect_route(
                "out_of_scope" if guard.get("assistant_request") == "refuse_internal" else intent,
                guard["reason"],
            ),
        }

    def _nlu_node(self, value: ResearchGraphState) -> dict[str, Any]:
        guard, user_message = value["guard"], value["user_message"]
        nlu = self._execute(
            value["trace"],
            "NLU",
            {
                "user_message": user_message,
                "history": value["history"],
                "memory": value["memory_context"],
                "request": guard.get("request", {}),
            },
            lambda: self.nlu.run(
                user_message,
                value["history"],
                value["memory_context"],
                request_scope=guard.get("request"),
                online_enabled=self.online_enabled,
            ),
            _nlu_fallback(
                user_message,
                intent="clarification",
                reason="NLU failed before producing a safe decision",
            ),
        )
        # Source and actions come from the original request, never its rewrite.
        request = dict(guard.get("request", {}))
        nlu["request"] = request
        source = request.get("search_source", "unspecified")
        if source == "unspecified":
            source = "web" if self.online_enabled else "local"
        nlu["effective_source"] = source
        if nlu.get("request_type") == "paper_discovery":
            nlu["web_sort_by"] = discovery_sort(user_message)
        online_request = (
            source in {"web", "both"} and nlu.get("request_type") == "paper_discovery"
        )
        unavailable = ""
        if not self.online_enabled and (
            source in {"web", "both"} or request.get("import_requested")
        ):
            unavailable = "当前是本地模式。请打开输入框旁的“联网模式”开关，再发送这条请求。本次没有搜索网络或下载文献。"
        elif (
            self.online_enabled
            and request.get("import_requested")
            and self.paper_importer is None
        ):
            unavailable = "请在网页工作台使用自动导入功能。本次没有下载或导入文献。"
        elif (
            request.get("import_requested")
            and nlu.get("request_type") != "paper_discovery"
        ):
            unavailable = "请说明要下载并导入的论文或研究主题。本次没有执行导入。"
        elif (
            self.online_enabled
            and source in {"web", "both"}
            and not online_request
            and request.get("search_source") != "unspecified"
        ):
            unavailable = "联网模式目前支持查找文献。请说明要查找的论文或研究主题。"
        if unavailable:
            route = "unsupported"
            reflection = {
                "action": "unsupported",
                "sufficient": False,
                "missing_information": "",
                "rewritten_query": "",
                "reason": unavailable,
                "source": "capability",
            }
        elif nlu.get("request_type") == "paper_discovery":
            route, reflection = "discovery", {}
            where = {
                "local": "本地论文库",
                "web": "arXiv",
                "both": "本地论文库和 arXiv",
            }[source]
            count = request.get("result_count")
            target = f"{count} 篇相关论文" if count else "相关论文"
            plan = f"我会先在{where}查找，按标题和摘要筛选{target}"
            plan += (
                "，再下载原文并加入论文库。"
                if request.get("import_requested")
                else "，然后列出结果。"
            )
            self._emit("acknowledgement", text=plan)
        elif nlu["needs_retrieval"]:
            route, reflection = "refinement", {}
        else:
            route = "direct"
            reflection = _reflect_route(nlu["intent"], "NLU deterministic route")
            if nlu.get("knowledge_mode") == "general" and nlu["intent"] in {
                "new_search",
                "follow_up",
            }:
                reflection = {
                    "action": "answer",
                    "sufficient": True,
                    "reason": "General domain explanation",
                    "missing_information": "",
                    "rewritten_query": "",
                    "source": "knowledge_policy",
                }
        if route in {"unsupported", "direct"}:
            value["trace"].skip(
                "Retrieve", unavailable or "NLU marked retrieval unnecessary"
            )
            value["trace"].skip(
                "Rerank",
                "没有执行搜索" if unavailable else "NLU marked retrieval unnecessary",
            )
        return {
            "nlu": nlu,
            "route": route,
            "reflection": reflection,
            "current_query": nlu["standalone_query"],
            "current_sparse": nlu.get("sparse_query_en"),
        }

    @staticmethod
    def _merge_chunks(previous, current):
        return list({item["chunk_id"]: item for item in [*previous, *current]}.values())

    def _failed_attempt(self, value, stage, error, *, attempt, candidates):
        reflection = _reflect_refusal(error, "supporting evidence", failed_stage=stage)
        for name in {"Retrieve": ("Rerank", "Reflect"), "Rerank": ("Reflect",)}.get(
            stage, ()
        ):
            value["trace"].skip(name, error).meta["attempt"] = attempt
        record = RetrievalAttempt(
            attempt,
            value["current_query"],
            candidates,
            [],
            reflection,
            status="error",
            error=error,
            sparse_query=value.get("current_sparse"),
        )
        return {
            "attempt": attempt,
            "retrieval_failed": True,
            "reflection": reflection,
            "attempts": [*value["attempts"], record],
        }

    def _retrieve_node(self, value: ResearchGraphState) -> dict[str, Any]:
        trace, nlu = value["trace"], value["nlu"]
        if value["route"] == "discovery":
            catalogue = self._execute(
                trace,
                "Retrieve",
                {
                    "query": nlu["standalone_query"],
                    "excluded_titles": nlu["excluded_titles"],
                    "mode": "catalogue",
                    "search_source": nlu["effective_source"],
                    "web_query": nlu["web_query"],
                    "sort_by": nlu.get("web_sort_by", "relevance"),
                },
                lambda: self._discover(nlu, nlu["effective_source"]),
                None,
            )
            trace.skip("Rerank", "按论文目录判断相关性，不使用段落前五名筛选")
            details = dict(getattr(self, "discovery_search", {}))
            trace.stages[-2].meta["search_details"] = details
            if catalogue is None:
                trace.skip("Reflect", "上游文献检索失败，本轮不进行候选筛选")
                reflection = {"action": "refuse", "sufficient": False, "source": "search_failure",
                    "reason": details.get("error", "文献检索未成功，请检查网络或论文索引后重新提交。"),
                    "missing_information": "", "rewritten_query": ""}
                return {"catalogue": None, "discovery_search": details,
                        "retrieval_failed": True, "reflection": reflection}
            if catalogue is not None:
                self._emit(
                    "progress",
                    message=f"找到 {len(catalogue)} 篇候选论文，正在筛选相关性",
                )
            return {"catalogue": catalogue, "discovery_search": details}
        attempt, query, sparse = (
            value["attempt"] + 1,
            value["current_query"],
            value["current_sparse"],
        )
        self._emit(
            "progress",
            message="正在检索论文依据"
            if attempt == 1
            else f"正在补充检索（第 {attempt} 次）",
        )
        candidates = self._execute(
            trace,
            "Retrieve",
            {"query": query, "sparse_query": sparse or query, "filters": None},
            lambda: self.refiner.retrieve.run(query, sparse_query=sparse),
            None,
            attempt=attempt,
        )
        trace.stages[-1].meta["candidate_ids"] = [
            item["chunk_id"] for item in candidates or []
        ]
        if candidates is None:
            return self._failed_attempt(
                value,
                "Retrieve",
                trace.stages[-1].error or "Retrieve failed",
                attempt=attempt,
                candidates=[],
            )
        self._emit("progress", message=f"检索到 {len(candidates)} 处候选依据，正在筛选")
        return {
            "attempt": attempt,
            "candidates": candidates,
            "attempt_evidence": [],
            "collected_candidates": self._merge_chunks(
                value["collected_candidates"], candidates
            ),
        }

    def _rerank_node(self, value: ResearchGraphState) -> dict[str, Any]:
        trace, candidates = value["trace"], value["candidates"]
        query = value["current_sparse"] or value["current_query"]
        evidence = self._execute(
            trace,
            "Rerank",
            {
                "query": query,
                "candidate_ids": [item["chunk_id"] for item in candidates],
                "top_k": self.refiner.top_k,
            },
            lambda: self.refiner.rerank.run(query, candidates, self.refiner.top_k),
            None,
            attempt=value["attempt"],
        )
        trace.stages[-1].meta["evidence_ids"] = [
            item["chunk_id"] for item in evidence or []
        ]
        if evidence is None:
            return self._failed_attempt(
                value,
                "Rerank",
                trace.stages[-1].error or "Rerank failed",
                attempt=value["attempt"],
                candidates=candidates,
            )
        self._emit(
            "progress", message=f"已筛选 {len(evidence)} 处依据，正在检查是否足够"
        )
        return {
            "attempt_evidence": evidence,
            "evidence": self._merge_chunks(value["evidence"], evidence),
        }

    def _reflect_node(self, value: ResearchGraphState) -> dict[str, Any]:
        trace, nlu = value["trace"], value["nlu"]
        if value["route"] in {"direct", "unsupported"}:
            stage_input = (
                {"request": nlu["request"]} if value["route"] == "unsupported" else nlu
            )
            trace.record(
                "Reflect",
                stage_input,
                value["reflection"],
                0.0,
                source="deterministic_route",
            )
            return {}
        if value["route"] == "discovery":
            catalogue = value["catalogue"]
            reflection = self._execute(
                trace,
                "Reflect",
                {"query": nlu["standalone_query"], "catalogue": catalogue},
                lambda: select_papers(
                    self.client,
                    f"Original request: {value['user_message']}\nResolved question (context): {nlu['standalone_query']}",
                    catalogue,
                    result_count=nlu["request"].get("result_count"),
                    search_source=nlu["effective_source"],
                    sort_by=nlu.get("web_sort_by", "relevance"),
                ),
                {
                    "action": "refuse",
                    "sufficient": False,
                    "reason": "论文查找失败。",
                    "source": "safe_fallback",
                },
            )
            reflection["search_details"] = value.get("discovery_search", {})
            selected = {match["paper_id"] for match in reflection.get("matches", [])}
            if reflection.get("source") == "catalogue":
                self._emit(
                    "progress",
                    message=f"已选择 {len(selected)} 篇相关论文"
                    if selected
                    else "筛选完成，本次没有找到匹配论文",
                )
            return {
                "reflection": reflection,
                "evidence": [
                    chunk
                    for item in catalogue or []
                    if item["paper_id"] in selected
                    for chunk in item["introduction_chunks"]
                ],
            }
        context = self._question_context(
            value["user_message"], value["history"], nlu, value["memory_context"]
        )
        reflection = self._execute(
            trace,
            "Reflect",
            {
                "query": nlu["standalone_query"],
                "retrieval_query": value["current_query"],
                "evidence_ids": [item["chunk_id"] for item in value["evidence"]],
                "attempt": value["attempt"],
                "max_second_retrievals": self.refiner.max_second_retrievals,
                "context": context,
            },
            lambda: self._reflect_evidence(value, context),
            None,
            attempt=value["attempt"],
        )
        error = trace.stages[-1].error
        if reflection is None:
            reflection = _reflect_refusal(
                error or "Reflect failed",
                "a validated evidence-sufficiency decision",
                failed_stage="Reflect",
            )
        else:
            trace.stages[-1].meta.update(
                action=reflection["action"], source=reflection.get("source", "unknown")
            )
        attempt = RetrievalAttempt(
            value["attempt"],
            value["current_query"],
            value["candidates"],
            value["attempt_evidence"],
            reflection,
            status="error" if error else "ok",
            error=error,
            sparse_query=value["current_sparse"],
        )
        update = {"reflection": reflection, "attempts": [*value["attempts"], attempt]}
        if self._after_reflect({**value, "reflection": reflection}) == "retrieve":
            query = reflection["rewritten_query"]
            update.update(
                current_query=query,
                current_sparse=reflection.get("sparse_query_en")
                or (
                    value["current_sparse"] if query == value["current_query"] else None
                ),
            )
        return update

    def _reflect_evidence(self, value, context):
        reflection = self.refiner.reflect.run(
            value["nlu"]["standalone_query"],
            value["evidence"],
            value["attempt"],
            self.refiner.max_second_retrievals,
            context=context,
        )
        if not isinstance(reflection, Mapping) or reflection.get("action") not in {
            "answer",
            "partial_answer",
            "retrieve_again",
            "clarify",
            "refuse",
        }:
            raise ValueError("Reflect returned an invalid decision")
        if reflection["action"] == "retrieve_again":
            if value["attempt"] > self.refiner.max_second_retrievals:
                return _reflect_refusal(
                    "Retrieval retry budget exhausted",
                    "supporting evidence",
                    source="policy",
                )
            if (
                not isinstance(reflection.get("rewritten_query"), str)
                or not reflection["rewritten_query"].strip()
            ):
                raise ValueError("Reflect retry requires a nonempty rewritten_query")
        return dict(reflection)

    def run(self, user_message: str, state: AgentState, *, execution_id: str | None = None) -> PipelineResult:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        if self.checkpointer:
            if not execution_id:
                raise ValueError("checkpointed executions require a stable execution_id")
            saved = self.graph.get_state(self._graph_config(execution_id))
            if saved.values:
                if saved.values["user_message"] != user_message:
                    raise CheckpointConflict("This execution belongs to a different question")
                return self.resume(execution_id, state)
        trace = TurnTrace(state.turn_count, user_message)
        history = list(state.messages)
        usage_start = len(getattr(self.client, "usage_calls", []))
        token_before = (
            int(getattr(self.client, "input_tokens", 0) or 0),
            int(getattr(self.client, "output_tokens", 0) or 0),
        )

        memory_error: str | None = None
        try:
            memory = ResearchMemory.from_dict(state.research_memory, state.memory_mode)
        except Exception as exc:  # noqa: BLE001 - corrupted persisted state is recoverable
            memory_error = (
                f"Invalid research memory was reset: {type(exc).__name__}: {exc}"
            )
            recovered_mode = (
                state.memory_mode if state.memory_mode in MEMORY_MODES else "compressed"
            )
            memory = ResearchMemory(mode=recovered_mode)
        memory_context = memory.context()

        value = self.graph.invoke(
            {
                "user_message": user_message,
                "history": history,
                "turn_number": state.turn_count + 1,
                "trace": trace,
                "memory": memory,
                "memory_context": memory_context,
                "memory_error": memory_error,
                "evidence": [],
                "collected_candidates": [],
                "candidates": [],
                "attempt_evidence": [],
                "attempts": [],
                "attempt": 0,
                "retrieval_failed": False,
                "catalogue": None,
                "checkpoint_fingerprint": execution_fingerprint(self.runtime_config, self.config)
                if self.checkpointer else "",
                "base_session_fingerprint": session_fingerprint(state),
                "graph_usage_calls": [], "graph_input_tokens": 0, "graph_output_tokens": 0,
                "execution_id": execution_id,
            },
            config=self._graph_config(execution_id),
            **({"durability": "sync"} if self.checkpointer else {}),
        )
        if self.checkpointer and self.graph.get_state(self._graph_config(execution_id)).next:
            raise ExecutionInterrupted("Execution paused at a saved node boundary")
        return self._commit(value, state, token_before, usage_start)

    def _graph_config(self, execution_id=None):
        config = {"recursion_limit": max(25, 3 * (self.refiner.max_second_retrievals + 1) + 7)}
        if execution_id:
            config["configurable"] = {"thread_id": execution_id}
        return config

    def resume(self, execution_id: str, state: AgentState) -> PipelineResult:
        if self.checkpointer is None:
            raise ValueError("Resuming requires a durable checkpointer")
        config = self._graph_config(execution_id)
        saved = self.graph.get_state(config)
        if not saved.values:
            raise KeyError("No checkpoint exists for this execution")
        value = saved.values
        if value["checkpoint_fingerprint"] != execution_fingerprint(self.runtime_config, self.config):
            raise CheckpointConflict("Code, model settings or corpus index changed; start a new execution")
        committed = state.last_execution_id == execution_id
        if not committed and session_fingerprint(state) != value["base_session_fingerprint"]:
            raise CheckpointConflict("The session changed after this execution started")
        if saved.next:
            self._emit("progress", message=f"正在从上次完成的位置继续（下一步：{saved.next[0]}）")
            if value.get("generated"):
                self._emit("answer_replace", text=value["generated"]["answer"])
            value = self.graph.invoke(None, config=config, durability="sync")
            if self.graph.get_state(config).next:
                raise ExecutionInterrupted("Execution paused at a saved node boundary")
        return self._commit(value, state, (0, 0), 0, already_committed=committed)

    def _generate_node(self, value: ResearchGraphState) -> dict[str, Any]:
        trace, nlu, reflection = value["trace"], value["nlu"], value["reflection"]
        user_message, history = value["user_message"], value["history"]
        evidence, catalogue, memory_context = (
            value["evidence"],
            value["catalogue"],
            value["memory_context"],
        )
        generated_fallback = {
            "answer": "本轮回答生成或校验失败，请用 /trace 查看原因。",
            "citations": [],
            "citation_validation": {"valid": False, "errors": ["Generate failed"]},
            "source": "safe_fallback",
            "fallback": True,
        }
        generated: dict[str, Any] = self._execute(
            trace,
            "Generate",
            {
                "user_message": user_message,
                "nlu": nlu,
                "reflection": reflection,
                "evidence_ids": [item["chunk_id"] for item in evidence],
            },
            lambda: self.generate.run(
                user_message,
                nlu,
                reflection,
                evidence,
                history=history,
                context=self._question_context(
                    user_message, history, nlu, memory_context
                ),
            ),
            generated_fallback,
        )
        self._emit("answer_replace", text=generated["answer"])

        if (
            self.online_enabled
            and nlu.get("request", {}).get("import_requested")
            and reflection.get("source") == "catalogue"
            and reflection["action"] == "answer"
        ):
            selected = {m["paper_id"] for m in reflection["matches"]}
            targets = [paper for paper in catalogue if paper["paper_id"] in selected]
            imported = self._execute(
                trace,
                "Import",
                {"titles": [p["title"] for p in targets]},
                lambda: self.paper_importer(targets),
                {"message": "自动导入未完成，请查看终端日志。", "status": "error"},
            )
            generated["answer"] += "\n\n" + imported["message"]
            self._emit("answer_replace", text=generated["answer"])
            if imported.get("status") == "error":
                trace.stages[-1].status = "error"

        update = {"generated": generated}
        if self.checkpointer and self.online_enabled and nlu.get("request", {}).get("import_requested"):
            # An explicitly requested import can publish a new index in this node.
            # Accept that known transition once the node has finished successfully.
            update["checkpoint_fingerprint"] = execution_fingerprint(self.runtime_config, self.config)
        return update

    def _memory_node(self, value: ResearchGraphState) -> dict[str, Any]:
        trace, nlu, reflection = value["trace"], value["nlu"], value["reflection"]
        user_message, history = value["user_message"], value["history"]
        evidence, generated, memory = (
            value["evidence"],
            value["generated"],
            value["memory"],
        )
        memory_error = value["memory_error"]
        # The final user-visible refusal takes precedence over Reflect's provisional answer.
        final_action = "refuse" if generated.get("fallback") else reflection["action"]
        memory_reflection = {**reflection, "action": final_action}

        memory_value = self._execute(
            trace,
            "Memory",
            {"mode": memory.mode, "citations": generated.get("citations", [])},
            lambda: self.memory_stage.run(
                memory,
                user_message=user_message,
                nlu=nlu,
                evidence=evidence,
                generated=generated,
                reflect=memory_reflection,
                traceable_context=history,
                turn_number=value["turn_number"],
            ),
            memory.to_dict(),
        )
        if memory_error is not None:
            memory_trace = trace.stages[-1]
            if memory_trace.status == "ok":
                memory_trace.status = "degraded"
            memory_trace.error = memory_error
            memory_trace.meta["recovered_from_invalid_state"] = True

        return {"memory_value": memory_value, "final_action": final_action}

    def _commit(self, value, state, token_before, usage_start, *, already_committed=False) -> PipelineResult:
        trace, nlu, reflection = value["trace"], value["nlu"], value["reflection"]
        user_message = value["user_message"]
        evidence, catalogue, generated = (
            value["evidence"],
            value["catalogue"],
            value["generated"],
        )
        memory, memory_value, final_action = (
            value["memory"],
            value["memory_value"],
            value["final_action"],
        )
        retrieval_state: dict[str, Any]
        if (
            nlu.get("request_type") == "paper_discovery"
            and reflection["action"] != "unsupported"
        ):
            retrieval_state = {
                "needs_retrieval": True,
                "mode": "catalogue",
                "initial_query": nlu["standalone_query"],
                "final_query": nlu["standalone_query"],
                "candidates": catalogue or [],
                "evidence": evidence,
                "attempts": [],
                "reflection": dict(reflection),
            }
        elif value["route"] != "refinement":
            retrieval_state = {
                "needs_retrieval": False,
                "initial_query": nlu["standalone_query"],
                "final_query": nlu["standalone_query"],
                "candidates": [],
                "evidence": [],
                "attempts": [],
                "reflection": dict(reflection),
            }
        else:
            retrieval_state = {
                "needs_retrieval": True,
                "initial_query": nlu["standalone_query"],
                "final_query": value["current_query"],
                "candidates": value["collected_candidates"],
                "evidence": evidence,
                "reflection": dict(reflection),
                "attempts": [attempt.to_dict() for attempt in value["attempts"]],
            }

        display_answer, references = format_references(
            generated["answer"],
            evidence,
            self.config.papers_meta_path,
        )
        generated["display_answer"] = display_answer
        generated["references"] = references
        citations = list(generated.get("citations", []))
        if already_committed:
            state = deepcopy(state)
        state.semantic_state = dict(nlu)
        state.retrieval_state = retrieval_state
        state.citations = citations
        state.research_memory = memory_value
        state.memory_mode = memory.mode
        if self.checkpointer:
            state.last_execution_id = value["execution_id"]
        state.messages.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": display_answer},
            ]
        )
        state.turn_count += 1
        state.total_input_tokens += value["graph_input_tokens"] if self.checkpointer else max(
            0, int(getattr(self.client, "input_tokens", 0) or 0) - token_before[0]
        )
        state.total_output_tokens += value["graph_output_tokens"] if self.checkpointer else max(
            0, int(getattr(self.client, "output_tokens", 0) or 0) - token_before[1]
        )
        final_status = (
            "degraded"
            if any(stage.status not in {"ok", "skipped"} for stage in trace.stages)
            else "ok"
        )
        trace.finish(final_status)
        state.turn_traces.append(trace)
        return PipelineResult(
            answer=display_answer,
            citations=citations,
            intent=nlu["intent"],
            action=final_action,
            evidence=evidence,
            trace=trace,
            references=references,
            usage=summarize_usage(value["graph_usage_calls"])
            if self.checkpointer else summarize_usage(self.client.usage_calls[usage_start:])
            if hasattr(self.client, "usage_calls")
            else None,
        )

    def _discover(self, nlu, source):
        self.discovery_search = {"requested_source": source}
        papers = []
        if source in {"local", "both"}:
            self._emit("progress", message="正在检索本地论文目录")
            papers.extend(
                {
                    **p,
                    "origin": "local",
                    "introduction_chunks": [
                        {**chunk, "origin": "local"}
                        for chunk in p["introduction_chunks"]
                    ],
                }
                for p in self.searcher.catalogue(nlu["excluded_titles"])
            )
        if source in {"web", "both"}:
            self._emit("progress", message="正在连接 arXiv 并检索论文")
            try:
                papers.extend(self.literature.search(nlu["web_query"], nlu["excluded_titles"],
                    sort_by=nlu.get("web_sort_by", "relevance")))
                details = getattr(self.literature, "last_search", {})
                if isinstance(details, Mapping):
                    self.discovery_search.update(details)
                if self.discovery_search.get("fallback"):
                    self._emit("progress", message="API 暂不可用，已通过 arXiv 官方搜索页取得候选论文")
            except Exception as exc:
                if isinstance(exc, LiteratureSearchError):
                    message = str(exc)
                elif isinstance(exc, TimeoutError):
                    message = "arXiv 检索连接超时，请检查网络后重新提交。"
                else:
                    message = "arXiv 文献检索未成功，请检查网络后重新提交。"
                self.discovery_search["error"] = message
                self.discovery_search["failure_type"] = type(exc).__name__
                if not papers:
                    raise LiteratureSearchError(message) from exc
                self.discovery_search.update(partial=True, warning="联网检索未成功，以下结果仅来自本地论文库，无法代表最新网络文献。")
        unique = {}
        for paper in papers:
            unique.setdefault(paper_key(paper["title"]), paper)
        return list(unique.values())
