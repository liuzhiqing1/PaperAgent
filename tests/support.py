"""Reusable offline evidence, model responses and searchers for regression tests."""

from __future__ import annotations

import json
import time
from typing import Any

WEB_HEADERS = {"X-PaperAgent": "workspace"}


def wait_web_job(client, job):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        value = client.get("/api/jobs/" + job["id"]).json()
        if value["status"] not in {"queued", "running"}:
            return value
        time.sleep(.01)
    raise AssertionError("web job did not finish")


def allow_guard(reason="paper question", **scope):
    return {"action": "allow", "reason": reason,
            "request": {"search_source": "unspecified", "result_count": None, "import_requested": False, **scope}}


def general_nlu(query="RAG 是什么", intent="new_search"):
    return {
        "intent": intent,
        "knowledge_mode": "general",
        "standalone_query": query,
        "needs_retrieval": False,
        "reason": "foundation",
        "resolved_references": [],
        "constraints": [],
        "comparison_targets": [],
    }


def supported_audit(answer):
    return json.dumps({"action": "answer", "claims": [
        {"id": i, "kind": "paper", "supported": True}
        for i, line in enumerate((line for line in answer.splitlines() if line.strip()), 1)
    ]})


EVIDENCE = {
    "chunk_id": "c1",
    "paper_id": "p1",
    "title": "Paper One",
    "section": "Method",
    "source": "fixture://p1",
    "chunk_index": 0,
    "text": "Verified evidence about a method.",
}


class ScriptedClient:
    def __init__(self, values):
        self.values = {
            key: list(value) if isinstance(value, list) else [value]
            for key, value in values.items()
        }
        self.input_tokens = 0
        self.output_tokens = 0

    def complete(self, stage, prompt):
        self.input_tokens += len(prompt) // 4
        value = self.values[stage].pop(0)
        self.output_tokens += len(value) // 4
        return value


class FakeSearcher:
    def __init__(self, batches=None):
        self.batches = list(batches or [[EVIDENCE]])
        self.calls = 0

    def candidates(self, query, mode="hybrid", filters=None):
        value = self.batches[min(self.calls, len(self.batches) - 1)]
        self.calls += 1
        return value

    def rerank_candidates(self, query, candidates, top_k):
        return candidates[:top_k]


def standard_client(**overrides):
    values = {
        "Guardrails": json.dumps(allow_guard()),
        "NLU": json.dumps(
            {
                "intent": "new_search",
                "standalone_query": "method",
                "resolved_references": [],
                "needs_retrieval": True,
                "reason": "new",
                "constraints": [],
                "comparison_targets": [],
            }
        ),
        "Reflect": json.dumps(
            {
                "sufficient": True,
                "action": "answer",
                "missing_information": "",
                "rewritten_query": "",
                "reason": "supported",
            }
        ),
        "Generate": "The method is supported [p1/c1]",
        "Grounding": supported_audit("The method is supported [p1/c1]"),
    }
    values.update(overrides)
    return ScriptedClient(values)


def fact(number, **overrides):
    return {
        "id": f"f{number}",
        "text": f"Result {number} holds only under condition X [p/c{number}]",
        "kind": "audited_claim",
        "source_chunk_ids": [f"c{number}"],
        "source_paper_ids": ["p"],
        "created_turn": number,
        "last_used_turn": number,
        **overrides,
    }


def record(chunk_id: str, text: str = "evidence") -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "paper_id": f"paper-{chunk_id}",
        "title": f"Paper {chunk_id}",
        "section": "Results",
        "text": text,
    }


class SequenceClient:
    def __init__(self, *responses: str | Exception):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, stage: str, prompt: str) -> str:
        self.calls.append((stage, prompt))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class RetrievalSearcher:
    def __init__(
        self,
        batches: list[list[dict[str, Any]]] | None = None,
        *,
        fail_retrieve: Exception | None = None,
        fail_retrieve_on_call: int | None = None,
        fail_rerank: Exception | None = None,
        invented_evidence: list[dict[str, Any]] | None = None,
    ):
        self.batches = batches if batches is not None else [[record("c1")]]
        self.fail_retrieve = fail_retrieve
        self.fail_retrieve_on_call = fail_retrieve_on_call
        self.fail_rerank = fail_rerank
        self.invented_evidence = invented_evidence
        self.candidate_calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.rerank_calls: list[tuple[str, list[str], int]] = []

    def candidates(
        self,
        query: str,
        *,
        mode: str,
        filters: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        self.candidate_calls.append((query, mode, filters))
        if self.fail_retrieve is not None and (
            self.fail_retrieve_on_call is None
            or len(self.candidate_calls) == self.fail_retrieve_on_call
        ):
            raise self.fail_retrieve
        index = min(len(self.candidate_calls) - 1, len(self.batches) - 1)
        return self.batches[index]

    def rerank_candidates(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        self.rerank_calls.append(
            (query, [item["chunk_id"] for item in candidates], top_k)
        )
        if self.fail_rerank is not None:
            raise self.fail_rerank
        if self.invented_evidence is not None:
            return self.invented_evidence
        return list(reversed(candidates))[:top_k]
