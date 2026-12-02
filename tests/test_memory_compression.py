"""Semantic memory replacement must be smaller, fully sourced and audited before commit."""

import json
from copy import deepcopy

import pytest

from agent import AgentState
from pipeline.memory import ResearchMemory
from pipeline.memory_compression import SemanticMemoryCompressor
from pipeline.orchestrator import ResearchPipeline
from research_cli import memory_payload
from tests.support import FakeSearcher, fact, standard_client


class CompressClient:
    model = "fixture"

    def __init__(self, proposal=None, audit=None):
        self.calls = []
        self.input_tokens = self.output_tokens = 0
        self.proposal = proposal
        self.audit = audit
        self.inputs = []

    def complete(self, stage, prompt):
        self.calls.append((stage, prompt))
        self.input_tokens += 100
        self.output_tokens += 20
        if stage == "MemoryCompress":
            self.inputs = json.loads(prompt.split("Inputs: ", 1)[1])
            default = {
                "summaries": [
                    {
                        "text": "Results hold only under condition X.",
                        "input_ids": [item["id"] for item in self.inputs],
                    }
                ]
            }
            value = self.proposal(default) if callable(self.proposal) else self.proposal
        else:
            default = {
                "summaries": [
                    {"index": 0, "supported": True, "qualifiers_preserved": True}
                ],
                "inputs": [
                    {"id": item["id"], "preserved": True} for item in self.inputs
                ],
            }
            value = self.audit(default) if callable(self.audit) else self.audit
        if isinstance(value, Exception):
            raise value
        if value is None:
            value = default
        return value if isinstance(value, str) else json.dumps(value)


def memory():
    facts = [fact(i) for i in range(6)]
    for item in facts[:2]:
        item["text"] = "The reported result holds only under condition X. " * 25
    result = ResearchMemory("compressed", verified_facts=facts, update_count=8)
    result.compression_token_threshold = result.estimated_tokens() - 1
    return result


def test_api_success_is_atomic_smaller_and_preserves_provenance_and_recent_facts():
    value = memory()
    before = deepcopy(value.verified_facts)
    client = CompressClient()
    assert SemanticMemoryCompressor(client).run(value, turn_number=12) is True
    assert [stage for stage, _ in client.calls] == [
        "MemoryCompress",
        "MemoryCompressAudit",
    ]
    assert value.verified_facts == before[2:]
    summary = value.summary[0]
    assert summary["source_fact_ids"] == ["f0", "f1"]
    assert summary["source_chunk_ids"] == ["c0", "c1"]
    assert summary["source_paper_ids"] == ["p"]
    assert summary["created_turn"] == 12
    assert value.compression_count == 1
    assert value.budget_status()["over_budget"] is False
    report = value.last_semantic_compression
    assert report["status"] == "applied"
    assert report["tokens_saved"] > 0
    assert report["calls"] == 2
    assert report["input_tokens"] == 200
    assert report["output_tokens"] == 40
    assert ResearchMemory.from_dict(value.to_dict()).to_dict() == value.to_dict()
    assert "source_fact_ids" not in value.context()["summary"][0]


@pytest.mark.parametrize(
    "proposal",
    [
        "not json",
        "[]",
        RuntimeError("provider offline"),
        {"summaries": []},
        {"summaries": [{"text": "claim", "input_ids": ["fact:invented"]}]},
        {"summaries": [{"text": "claim", "input_ids": ["m0"]}]},
        {
            "summaries": [
                {"text": "claim", "input_ids": ["m0", "m0", "m1"]}
            ]
        },
        {
            "summaries": [
                {"text": "claim [fake/chunk]", "input_ids": ["m0", "m1"]}
            ]
        },
        {
            "summaries": [
                {
                    "text": "claim",
                    "input_ids": ["m0", "m1"],
                    "source_chunk_ids": ["invented"],
                }
            ]
        },
        {
            "summaries": [
                {"text": "long text " * 1000, "input_ids": ["m0", "m1"]}
            ]
        },
    ],
)
def test_bad_proposals_do_not_delete_history_or_call_audit(proposal):
    value = memory()
    before = deepcopy(value.context())
    client = CompressClient(proposal=proposal)
    assert SemanticMemoryCompressor(client).run(value) is False
    assert value.context() == before
    assert value.compression_count == 0
    assert value.last_semantic_compression["status"] == "failed"
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "audit",
    [
        RuntimeError("audit offline"),
        "bad json",
        {"summaries": [], "inputs": []},
        lambda d: {
            **d,
            "summaries": [
                {"index": 0, "supported": False, "qualifiers_preserved": True}
            ],
        },
        lambda d: {
            **d,
            "summaries": [
                {"index": 0, "supported": True, "qualifiers_preserved": False}
            ],
        },
        lambda d: {
            **d,
            "summaries": [
                {"index": True, "supported": True, "qualifiers_preserved": True}
            ],
        },
        lambda d: {**d, "inputs": [*d["inputs"], d["inputs"][0]]},
        lambda d: {**d, "inputs": [{"id": "m0", "preserved": True}]},
        lambda d: {
            **d,
            "inputs": [
                {"id": "m0", "preserved": False},
                {"id": "m1", "preserved": True},
            ],
        },
    ],
)
def test_audit_failure_preserves_complete_original_records(audit):
    value = memory()
    facts, summary = deepcopy(value.verified_facts), deepcopy(value.summary)
    client = CompressClient(audit=audit)
    assert SemanticMemoryCompressor(client).run(value) is False
    assert value.verified_facts == facts
    assert value.summary == summary
    assert len(client.calls) == 2
    assert value.last_semantic_compression["tokens_saved"] == 0


@pytest.mark.parametrize(
    "case",
    ["off", "on", "under_budget", "protected", "legacy", "no_client", "oversized"],
)
def test_ineligible_work_does_not_call_api(case):
    value = memory()
    client = CompressClient()
    kwargs = {}
    if case in ("off", "on"):
        value.mode = case
    elif case == "under_budget":
        value.compression_token_threshold = 100000
    elif case == "protected":
        value.citations = ["c0", "c1"]
    elif case == "legacy":
        for item in value.verified_facts:
            item["kind"] = "legacy_excerpt"
    elif case == "oversized":
        kwargs["max_input_chars"] = 10
    compressor = SemanticMemoryCompressor(
        None if case == "no_client" else client, **kwargs
    )
    assert compressor.run(value) is False
    assert client.calls == []
    assert value.last_semantic_compression["status"] == "skipped"


def test_unchanged_failure_is_cooled_down_but_can_retry_after_three_updates():
    value = memory()
    client = CompressClient(proposal=RuntimeError("transient"))
    compressor = SemanticMemoryCompressor(client)
    compressor.run(value)
    value = ResearchMemory.from_dict(value.to_dict())
    value.update_count += 1
    compressor.run(value)
    assert len(client.calls) == 1
    assert value.last_semantic_compression["reason"] == "cooldown"
    value.update_count += 2
    compressor.run(value)
    assert len(client.calls) == 2


def test_existing_summaries_can_be_merged_without_losing_original_source_ids():
    value = memory()
    value.summary = [
        {
            "id": "s-old",
            "kind": "semantic_summary",
            "text": "Old result under X. " * 30,
            "source_fact_ids": ["f-older"],
            "source_chunk_ids": ["c-older"],
            "source_paper_ids": ["p", "p-older"],
            "created_turn": 1,
        }
    ]
    assert SemanticMemoryCompressor(CompressClient()).run(value)
    assert len(value.summary) == 1
    assert value.summary[0]["source_fact_ids"] == ["f-older", "f0", "f1"]
    assert value.summary[0]["source_chunk_ids"] == ["c-older", "c0", "c1"]
    assert value.summary[0]["input_summary_ids"] == ["s-old"]


def test_compression_uses_short_ids_but_retains_source_mapping_locally():
    value = memory()
    client = CompressClient()
    assert SemanticMemoryCompressor(client).run(value)
    assert [item["id"] for item in client.inputs] == ["m0", "m1"]
    assert all(set(item) == {"id", "text", "source_paper_ids"} for item in client.inputs)
    assert value.last_semantic_compression["input_ids"] == ["fact:f0", "fact:f1"]
    assert value.summary[0]["source_chunk_ids"] == ["c0", "c1"]


def test_existing_summaries_are_not_recompressed_without_new_eligible_facts():
    value = memory()
    client = CompressClient()
    compressor = SemanticMemoryCompressor(client)
    assert compressor.run(value)
    value.compression_token_threshold = 1
    value.update_count += 1
    before = deepcopy(value.context())
    assert compressor.run(value) is False
    assert value.context() == before
    assert len(client.calls) == 2
    assert value.last_semantic_compression["reason"] == "no_new_history"


def test_new_facts_are_not_starved_by_a_full_batch_of_summaries():
    value = memory()
    value.summary = [{"id": "s-old", "kind": "semantic_summary", "text": "Old result under X. " * 30,
                      "source_fact_ids": ["older"], "source_chunk_ids": ["older"], "source_paper_ids": ["p"]}]
    client = CompressClient()
    assert SemanticMemoryCompressor(client, max_items=1).run(value)
    assert value.last_semantic_compression["input_ids"] == ["fact:f0"]
    assert len(value.verified_facts) == 5
    assert value.summary[0]["id"] == "s-old"


def test_unrelated_paper_summaries_are_not_sent_to_the_model_or_rewritten():
    value = memory()
    old = {"id": "s-other", "kind": "semantic_summary", "text": "Other result under Y.",
           "source_fact_ids": ["other-fact"], "source_chunk_ids": ["other-chunk"], "source_paper_ids": ["other"]}
    value.summary = [deepcopy(old)]
    client = CompressClient()
    assert SemanticMemoryCompressor(client).run(value)
    assert value.summary[0] == old
    assert all(item["source_paper_ids"] == ["p"] for item in client.inputs)


def test_current_summary_is_protected_and_batch_limit_leaves_other_history_intact():
    value = memory()
    current = {
        "id": "s-current",
        "kind": "semantic_summary",
        "text": "Current result under X.",
        "source_fact_ids": ["f-current"],
        "source_chunk_ids": ["current"],
        "source_paper_ids": ["p"],
        "created_turn": 1,
    }
    value.summary = [deepcopy(current)]
    value.citations = ["current"]
    client = CompressClient()
    assert SemanticMemoryCompressor(client, max_items=1).run(value)
    assert len(client.inputs) == 1
    assert value.summary[0] == current
    assert "f1" in [item["id"] for item in value.verified_facts]


def test_conflicting_stored_ids_cannot_delete_a_protected_fact():
    value = memory()
    value.verified_facts[-1]["id"] = "f0"
    before = deepcopy(value.verified_facts)
    client = CompressClient()
    assert SemanticMemoryCompressor(client).run(value) is False
    assert value.verified_facts == before
    assert client.calls == []


def test_pipeline_uses_shared_client_tokens_and_preserves_current_turn_when_compression_fails():
    qa = standard_client()
    compression = CompressClient(audit=RuntimeError("audit unavailable"))

    class SharedClient:
        input_tokens = output_tokens = 0

        def complete(self, stage, prompt):
            client = compression if stage.startswith("MemoryCompress") else qa
            try:
                return client.complete(stage, prompt)
            finally:
                self.input_tokens = qa.input_tokens + compression.input_tokens
                self.output_tokens = qa.output_tokens + compression.output_tokens

    client = SharedClient()
    value = memory()
    state = AgentState(research_memory=value.to_dict(), turn_count=10)
    result = ResearchPipeline(client=client, searcher=FakeSearcher()).run(
        "method", state
    )
    assert result.trace.status == "ok"
    assert result.answer in state.messages[-1]["content"]
    assert state.research_memory["facts"][-1]["created_turn"] == 11
    assert len(state.research_memory["facts"]) == 7
    report = result.trace.stages[-1].output["last_semantic_compression"]
    assert report["status"] == "failed"
    assert state.total_input_tokens == client.input_tokens
    assert memory_payload(state)["last_semantic_compression"]["calls"] == 2
