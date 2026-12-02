"""Lossless rule passes and explicit handoff when the token target cannot be met."""

import json
from copy import deepcopy

import pytest

from agent import AgentState
from pipeline.memory import ResearchMemory
from pipeline.orchestrator import ResearchPipeline
from research_cli import memory_payload
from tests.support import FakeSearcher, fact, standard_client


def test_count_actual_reduction_and_stop_recounting_no_ops():
    original = fact(1)
    duplicate = fact(1, id="another-id", created_turn=2, last_used_turn=5)
    memory = ResearchMemory("compressed", verified_facts=[original, duplicate],
                            compression_token_threshold=1)
    before = memory.estimated_tokens()
    assert memory.maybe_compress() is True
    assert memory.compressed is True
    assert memory.compression_count == 1
    assert memory.verified_facts == [fact(1, last_used_turn=5)]
    assert memory.last_compression["before_tokens"] == before
    assert memory.last_compression["after_tokens"] < before
    assert memory.last_compression["tokens_saved"] > 0
    assert memory.maybe_compress() is False
    assert memory.compression_count == 1
    assert memory.last_compression["tokens_saved"] == 0
    assert memory.budget_status()["over_budget"] is True


def test_rule_pass_can_meet_budget_when_duplicates_are_the_cause():
    single = ResearchMemory("compressed", verified_facts=[fact(1)])
    target = single.estimated_tokens()
    memory = ResearchMemory("compressed", verified_facts=[fact(1), fact(1)],
                            compression_token_threshold=target)
    assert memory.maybe_compress() is True
    assert memory.estimated_tokens() == target
    assert memory.budget_status()["status"] == "within_budget"
    assert memory.budget_status()["semantic_candidate_ids"] == []


def test_unique_old_claims_survive_for_semantic_step_with_recent_and_current_protected():
    facts = [fact(i) for i in range(1, 9)]
    memory = ResearchMemory("compressed", verified_facts=deepcopy(facts), citations=["c1"],
                            constraints=["Preserve condition X"],
                            comparison_targets=["Paper A", "Paper B"],
                            compression_token_threshold=1, recent_fact_limit=3)
    assert memory.maybe_compress() is False
    budget = memory.budget_status()
    assert budget["status"] == "needs_semantic_compression"
    assert budget["semantic_candidate_ids"] == ["f2", "f3", "f4", "f5"]
    assert budget["protected_fact_count"] == 4
    assert memory.verified_facts == facts
    assert memory.constraints == ["Preserve condition X"]
    assert memory.comparison_targets == ["Paper A", "Paper B"]
    assert memory.summary == []


def test_distinct_sources_or_qualifications_are_not_merged():
    facts = [fact(1), fact(1, id="different-source", source_chunk_ids=["c2"]),
             fact(1, id="different-text", text="Only under condition Y [p/c1]")]
    memory = ResearchMemory("compressed", verified_facts=deepcopy(facts))
    assert memory.compress() is False
    assert memory.verified_facts == facts


def test_estimate_counts_prompt_only_and_excludes_storage_statistics():
    memory = ResearchMemory("compressed", verified_facts=[fact(1)],
                            constraints=["只比较条件成立时的结果"])
    prompt = json.dumps(memory.context(), ensure_ascii=False, sort_keys=True, default=str)
    ascii_chars = sum(ord(char) < 128 for char in prompt)
    assert memory.estimated_tokens() == (ascii_chars + 3) // 4 + len(prompt) - ascii_chars
    tokens = memory.estimated_tokens()
    memory.last_compression = {"large_diagnostic": "x" * 2000}
    memory.compression_count = 1000
    memory.update_count = 1000
    memory.verified_facts[0]["created_turn"] = 1000000
    assert memory.estimated_tokens() == tokens
    assert "created_turn" not in memory.context()["facts"][0]
    assert "id" not in memory.context()["facts"][0]
    assert memory.to_dict()["facts"][0]["created_turn"] == 1000000


@pytest.mark.parametrize("mode", ["off", "on"])
def test_disabled_compression_never_reports_semantic_work(mode):
    memory = ResearchMemory(mode, verified_facts=[fact(i) for i in range(8)],
                            compression_token_threshold=1)
    before = deepcopy(memory.verified_facts)
    assert memory.maybe_compress() is False
    assert memory.verified_facts == before
    assert memory.budget_status()["status"] == "disabled"
    assert memory.budget_status()["semantic_candidate_ids"] == []
    assert memory.estimated_tokens() == 0 if mode == "off" else memory.estimated_tokens() > 1


def test_emergency_cap_is_reported_and_prefers_current_fact():
    memory = ResearchMemory("compressed", verified_facts=[fact(i) for i in range(5)],
                            citations=["c0"], hard_item_limit=2, recent_fact_limit=1,
                            compression_token_threshold=10000)
    assert memory.maybe_compress() is True
    assert [f["id"] for f in memory.verified_facts] == ["f0", "f4"]
    assert memory.last_compression["rules_attempted"] is False
    assert memory.last_compression["hard_limit_dropped"] == {"verified_facts": 3}


def test_roundtrip_cli_and_trace_expose_budget_without_putting_it_in_prompt():
    memory = ResearchMemory("compressed", verified_facts=[fact(i) for i in range(8)],
                            compression_token_threshold=1)
    memory.maybe_compress()
    saved = memory.to_dict()
    restored = ResearchMemory.from_dict(saved)
    assert restored.to_dict() == saved
    payload = memory_payload(AgentState(research_memory=saved))
    assert payload["budget"]["status"] == "needs_semantic_compression"
    assert payload["last_compression"]["changed"] is False
    state = AgentState(research_memory=saved)
    result = ResearchPipeline(client=standard_client(), searcher=FakeSearcher()).run("method", state)
    assert result.trace.stages[-1].output["budget"]["over_budget"] is True
    assert "budget" not in restored.context()


def test_recent_limit_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        ResearchMemory(recent_fact_limit=0)


@pytest.mark.parametrize("field,value", [
    ("facts", ["invalid fact"]),
    ("facts", [fact(1, source_chunk_ids=None)]),
    ("facts", [fact(1, source_chunk_ids=[{}])]),
    ("active", {"citations": [{}]}),
])
def test_invalid_saved_shapes_are_reported_by_cli(field, value):
    saved = ResearchMemory().to_dict()
    saved[field] = value
    payload = memory_payload(AgentState(research_memory=saved))
    assert payload["memory"] == {}
    assert payload["error"].startswith("TypeError:")
