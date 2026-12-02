"""Memory v2 provenance, lifecycle, migration and consumer regressions."""

from copy import deepcopy

import pytest

from eval.run_evaluation import _retained_memory_items
from pipeline.memory import ResearchMemory
from pipeline.stages import MemoryStage

EVIDENCE = [{"paper_id": "p1", "chunk_id": "c1", "title": "Paper One",
             "text": "Introductory material. The result holds only under condition X."}]
CLAIM = "The result holds only under condition X [p1/c1]"


def generated(text=CLAIM):
    return {"answer": text, "citations": ["c1"], "grounding_validation": {
        "valid": True, "action": "answer", "all_claims_covered": True,
        "claims": [{"text": text, "supported": True}],
    }}


def update(memory, output=None, turn=8, **kwargs):
    return MemoryStage().run(
        memory, user_message="Paper One", nlu=kwargs.pop("nlu", {}),
        evidence=EVIDENCE, generated=generated() if output is None else output,
        reflect=kwargs.pop("reflect", {"action": "answer"}),
        turn_number=turn, **kwargs,
    )


def test_audited_answer_is_stored_whole_with_sources_and_stable_identity():
    memory = ResearchMemory("on")
    first = update(memory)
    fact = first["facts"][0]
    assert fact["text"] == CLAIM
    assert fact["kind"] == "audited_claim"
    assert fact["source_chunk_ids"] == ["c1"]
    assert fact["source_paper_ids"] == ["p1"]
    assert fact["created_turn"] == fact["last_used_turn"] == 8
    second = update(memory, turn=11)
    assert len(second["facts"]) == 1
    assert second["facts"][0]["id"] == fact["id"]
    assert second["facts"][0]["created_turn"] == 8
    assert second["facts"][0]["last_used_turn"] == 11
    assert first["facts"][0]["last_used_turn"] == 8  # Trace snapshot is detached.
    assert second["summary"] == []
    assert set(memory.context()) == {"active", "facts", "summary"}


@pytest.mark.parametrize("invalid", ["no_audit", "unsupported", "not_in_answer",
                                      "unknown_chunk", "wrong_paper", "no_citation",
                                      "incomplete", "refused"])
def test_untrusted_claims_never_become_facts(invalid):
    output = generated()
    audit = output["grounding_validation"]
    if invalid == "no_audit":
        output.pop("grounding_validation")
    elif invalid == "unsupported":
        audit["claims"][0]["supported"] = False
    elif invalid == "not_in_answer":
        audit["claims"][0]["text"] = "Invented [p1/c1]"
    elif invalid == "unknown_chunk":
        output = generated("Invented [p1/c9]")
    elif invalid == "wrong_paper":
        output = generated("Invented [p9/c1]")
    elif invalid == "no_citation":
        output = generated("Invented")
    elif invalid == "incomplete":
        audit["all_claims_covered"] = False
    else:
        audit["action"] = "refuse"
    assert update(ResearchMemory("on"), output)["facts"] == []


def test_refusal_does_not_commit_claims_even_with_a_stale_successful_audit():
    assert update(ResearchMemory("on"), reflect={"action": "refuse"})["facts"] == []


def test_legacy_session_migrates_without_claiming_excerpts_are_verified():
    old = {"entities": ["Paper One"], "confirmed_papers": [
        {"paper_id": "p1", "title": "Paper One"}], "verified_facts": [
            {"paper_id": "p1", "chunk_id": "c1", "excerpt": "Old truncated excerpt"}],
        "update_count": 3}
    snapshot = deepcopy(old)
    memory = ResearchMemory.from_dict(old, "on")
    saved = memory.to_dict()
    assert saved["schema_version"] == 2
    assert saved["active"]["entities"] == ["Paper One"]
    fact = saved["facts"][0]
    assert fact["kind"] == "legacy_excerpt"
    assert fact["text"] == "Old truncated excerpt"
    assert fact["source_chunk_ids"] == ["c1"]
    assert fact["created_turn"] is None
    assert saved["summary"] == []
    assert ResearchMemory.from_dict(saved, "on").to_dict() == saved
    assert old == snapshot
    assert "verified_facts" not in saved  # No duplicate authoritative wire format.


def test_new_task_resets_focus_but_retains_history_and_follow_up_keeps_focus():
    memory = ResearchMemory("on")
    update(memory, nlu={"intent": "new_search", "constraints": ["Paper One"],
                        "comparison_targets": ["Paper One"]})
    memory.update(user_message="New task", nlu={"intent": "new_search"},
                  evidence=[], citations=[])
    assert memory.context()["active"]["papers"] == []
    assert memory.context()["active"]["constraints"] == []
    assert len(memory.context()["facts"]) == 1
    update(memory, nlu={"intent": "follow_up", "resolved_references": ["Paper One"]})
    memory.update(user_message="What about it?", nlu={"intent": "follow_up"},
                  evidence=[], citations=[])
    assert memory.context()["active"]["entities"] == ["Paper One"]
    assert memory.context()["active"]["papers"][0]["paper_id"] == "p1"


def test_rule_compression_preserves_complete_claims_and_source_links():
    memory = ResearchMemory("compressed", compression_token_threshold=1)
    text = "A long result " * 40 + "only under condition X [p1/c1]"
    result = update(memory, generated(text))
    assert result["compressed"] is False
    assert result["budget"]["status"] == "no_eligible_facts"
    assert result["facts"][0]["text"] == text
    assert result["facts"][0]["source_chunk_ids"] == ["c1"]
    assert result["summary"] == []


def test_retention_metric_reads_current_focus_and_historical_sources():
    memory = ResearchMemory("on")
    value = update(memory, nlu={"resolved_references": ["Paper One"]})
    assert set(_retained_memory_items(value)) >= {"Paper One", "p1", "c1"}
    assert _retained_memory_items({"entities": ["legacy"]}) == ["legacy"]


def test_incomplete_v2_is_rejected_instead_of_silently_losing_facts():
    with pytest.raises(ValueError, match="requires"):
        ResearchMemory.from_dict({"schema_version": 2, "facts": []})


def test_loading_and_updating_does_not_mutate_saved_state():
    saved = update(ResearchMemory("on"))
    snapshot = deepcopy(saved)
    restored = ResearchMemory.from_dict(saved, "on")
    update(restored, turn=9)
    assert saved == snapshot
    assert restored.to_dict()["facts"][0]["last_used_turn"] == 9
