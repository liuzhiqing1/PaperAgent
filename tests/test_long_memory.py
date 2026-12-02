"""Dataset provenance, isolation of solver inputs, fair modes and failure accounting."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from eval.datasets import read_jsonl
from eval.long_memory_data import DEFAULT_DATA, build, validate
from eval.run_long_memory import (
    CachedClient,
    judge_probe,
    probe_prompt,
    run_dialogue,
    summarize,
)
from pipeline.memory import ResearchMemory
from retrieval.config import RetrievalConfig


def corpus_for(rows):
    return {
        ref["chunk_id"]: dict(ref, text=ref["support_quote"])
        for row in rows
        for ref in row["references"]
    }


class Client:
    model = "fixture"

    def __init__(self, *, fail_probe=False, fail_judge=False):
        self.input_tokens = self.output_tokens = 0
        self.events = []
        self.prompts = []
        self.fail_probe = fail_probe
        self.fail_judge = fail_judge

    def complete(self, stage, prompt):
        self.input_tokens += 10
        self.output_tokens += 5
        self.events.append(
            {"stage": stage, "cached": False, "input_tokens": 10, "output_tokens": 5}
        )
        self.prompts.append((stage, prompt))
        if stage == "MemoryCompress":
            inputs = json.loads(prompt.split("Inputs: ", 1)[1])
            return json.dumps(
                {
                    "summaries": [
                        {
                            "text": "\n".join(item["text"] for item in inputs),
                            "input_ids": [item["id"] for item in inputs],
                        }
                    ]
                }
            )
        if stage == "MemoryCompressAudit":
            value = json.loads(
                prompt.split("Original inputs: ", 1)[1].split(
                    "\nProposed replacement: ", 1
                )[0]
            )
            return json.dumps(
                {
                    "summaries": [
                        {"index": 0, "supported": True, "qualifiers_preserved": True}
                    ],
                    "inputs": [{"id": item["id"], "preserved": True} for item in value],
                }
            )
        if stage == "LongMemoryProbe":
            if self.fail_probe:
                raise RuntimeError("probe failed")
            return "Unknown: fixture response for infrastructure testing only."
        if stage == "LongMemoryJudge":
            if self.fail_judge:
                return "{}"
            value = json.loads(prompt.split("\n", 1)[1])
            return json.dumps(
                {
                    "criteria": [
                        {
                            "id": c["id"],
                            "memory_preserved": False,
                            "answer_correct": False,
                            "reason": "fixture",
                        }
                        for c in value["rubric"]
                    ],
                    "unsupported_answer": False,
                }
            )
        raise AssertionError(stage)


def test_frozen_dataset_rebuilds_and_has_six_long_dialogues():
    rows = read_jsonl(DEFAULT_DATA)
    assert rows == build()
    stats = validate(rows, corpus_for(rows))
    assert stats["conversations"] == 6
    assert stats["turns"] == 96
    assert stats["probes"] == 18
    assert all(
        row["annotation_status"].endswith("pending_human_semantic_review")
        for row in rows
    )


@pytest.mark.parametrize(
    "damage", ["quote", "paper", "order", "recent", "duplicate", "rubric"]
)
def test_validator_rejects_false_provenance_or_leaking_design(damage):
    rows = deepcopy(build()[:16])
    corpus = corpus_for(rows)
    if damage == "quote":
        rows[0]["references"][0]["support_quote"] = "fabricated quote"
    elif damage == "paper":
        rows[0]["references"][0]["paper_id"] = "wrong"
    elif damage == "order":
        rows[1]["turn"] = 3
    elif damage == "recent":
        rows[6]["references"] = deepcopy(rows[0]["references"])
    elif damage == "duplicate":
        rows[1]["id"] = rows[0]["id"]
    else:
        rows[7]["criteria"][0]["source_chunk_id"] = "invented"
    with pytest.raises(ValueError):
        validate(rows, corpus)


def test_gold_quotes_and_rubric_are_not_in_probe_prompt():
    row = build()[7]
    prompt = probe_prompt(row, [], ResearchMemory("off"))
    assert row["query"] in prompt
    assert row["references"][0]["support_quote"] not in prompt
    assert row["references"][0]["chunk_id"] not in prompt
    assert "rubric" not in prompt
    assert "target_turns" not in prompt


@pytest.mark.parametrize("variant", ["off", "on", "rules", "semantic"])
def test_replay_modes_and_history_exposure(variant):
    rows = build()[:16]
    client, judge = Client(), Client()
    result = run_dialogue(
        rows,
        variant=variant,
        suite="replay",
        client=client,
        judge=judge,
        retrieval=RetrievalConfig(),
        budget=1,
    )
    assert len(result) == 16
    assert all(row["status"] == "ok" for row in result)
    assert len([row for row in result if row["probe"]]) == 3
    for row in result:
        if row["probe"]:
            assert row["exposure"]["target_markers_absent_from_recent_history"]
            assert row["judge_status"] == "ok"
    stages = [stage for stage, _ in client.prompts]
    if variant != "semantic":
        assert not any(stage.startswith("MemoryCompress") for stage in stages)
    else:
        assert "MemoryCompress" in stages
        assert any(
            (row.get("semantic") or {}).get("status") == "applied" for row in result
        )
    if variant == "off":
        assert all(row["memory_after"]["facts"] == [] for row in result)
    else:
        assert (
            result[-1]["memory_after"]["facts"] or result[-1]["memory_after"]["summary"]
        )
    summary = summarize(result)[f"replay/{variant}"]
    assert summary["probes"] == 3
    assert summary["answer_success_rate_all_probes"] == 0
    assert summary["judge_input_tokens"] == 30


def test_failed_judges_are_not_silently_excluded_from_denominator():
    result = run_dialogue(
        build()[:16],
        variant="on",
        suite="replay",
        client=Client(),
        judge=Client(fail_judge=True),
        retrieval=RetrievalConfig(),
    )
    summary = summarize(result)["replay/on"]
    assert summary["judged_probes"] == 0
    assert summary["probes"] == 3
    assert summary["answer_success_rate_all_probes"] == 0
    assert summary["post_summary_nonrecent_success_rate"] is None


def test_failed_turn_blocks_following_turns_and_counts_remaining_probes():
    result = run_dialogue(
        build()[:16],
        variant="on",
        suite="replay",
        client=Client(fail_probe=True),
        judge=Client(),
        retrieval=RetrievalConfig(),
    )
    assert result[7]["status"] == "failed"
    assert all(row["status"] == "blocked" for row in result[8:])
    summary = summarize(result)["replay/on"]
    assert summary["probes"] == 3
    assert summary["failed_or_blocked_turns"] == 9


def test_judge_rejects_duplicate_checks():
    row = build()[7]

    class BadJudge:
        def complete(self, stage, prompt):
            check = {
                "id": row["criteria"][0]["id"],
                "memory_preserved": True,
                "answer_correct": True,
                "reason": "x",
            }
            return json.dumps({"criteria": [check, check], "unsupported_answer": False})

    with pytest.raises(ValueError, match="duplicated"):
        judge_probe(BadJudge(), row, "answer", ResearchMemory())


def test_cache_is_reused_without_billing_again_and_records_hit(tmp_path, monkeypatch):
    class Backend:
        def __init__(self, config):
            self.model = config["model"]
            self.input_tokens = self.output_tokens = 0

        def complete(self, stage, prompt):
            self.input_tokens += 12
            self.output_tokens += 3
            return "cached result"

    monkeypatch.setattr("eval.run_long_memory.NativeProviderClient", Backend)
    first = CachedClient({"model": "fixture", "api_key": "private"}, tmp_path)
    assert first.complete("stage", "prompt") == "cached result"
    second = CachedClient({"model": "fixture", "api_key": "private"}, tmp_path)
    second.complete("stage", "prompt")
    assert second.events[0]["cached"] is True
    assert second.input_tokens == 12
    assert second.backend.input_tokens == 0
    assert "private" not in "".join(
        path.read_text() for path in tmp_path.glob("*.json")
    )
    third = CachedClient({"model": "different"}, tmp_path)
    third.complete("stage", "prompt")
    assert third.events[0]["cached"] is False


@pytest.mark.parametrize("variant", ["off", "on", "rules", "semantic"])
def test_e2e_runs_real_pipeline_with_evaluation_only_memory_switch(variant):
    from tests.support import FakeSearcher, standard_client

    client = standard_client()
    client.values = {key: value * 16 for key, value in client.values.items()}
    result = run_dialogue(
        build()[:16],
        variant=variant,
        suite="e2e",
        client=client,
        judge=Client(),
        retrieval=RetrievalConfig(),
        searcher=FakeSearcher(),
    )
    assert len(result) == 16
    assert all(row["status"] == "ok" for row in result)
    assert all(len(row["trace"]["stages"]) == 7 for row in result)
    assert result[7]["answer"].startswith("The method is supported [1]\n\n参考文献")
    assert result[7]["gold_retrieved"] is False
    assert sum(row["input_tokens"] for row in result) == client.input_tokens
    if variant == "rules":
        assert all(row["semantic"]["calls"] == 0 for row in result)
    if variant == "off":
        assert all(not row["memory_after"]["facts"] for row in result)


def test_cli_resume_is_free_and_changed_budget_rejects_checkpoint(
    tmp_path, monkeypatch
):
    import sys

    from eval import run_long_memory as runner
    from eval.datasets import write_jsonl

    rows = build()[:16]
    data = tmp_path / "data.jsonl"
    write_jsonl(data, rows)
    config = RetrievalConfig(corpus_dir=tmp_path / "corpus")
    write_jsonl(config.chunks_path, list(corpus_for(rows).values()))
    output = tmp_path / "results"

    class Backend(Client):
        def __init__(self, config):
            super().__init__()
            self.model = config["model"]

    monkeypatch.setattr(runner, "NativeProviderClient", Backend)
    monkeypatch.setattr(runner, "RetrievalConfig", lambda: config)
    monkeypatch.setattr(runner, "load_config", lambda: {"model": "fixture"})
    monkeypatch.setattr(runner, "has_api_key", lambda _: True)
    argv = [
        "run_long_memory",
        "--data",
        str(data),
        "--output-dir",
        str(output),
        "--variants",
        "off",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    first = json.loads((output / "invocation_usage.json").read_text())
    assert first["new_task_calls"] == first["new_judge_calls"] == 3
    runner.main()
    resumed = json.loads((output / "invocation_usage.json").read_text())
    assert resumed["resumed_dialogues"] == 1
    assert resumed["new_task_calls"] == resumed["new_judge_calls"] == 0
    monkeypatch.setattr(sys, "argv", argv + ["--budget", "256"])
    with pytest.raises(ValueError, match="changed"):
        runner.main()


def test_dry_run_never_loads_credentials_or_creates_output(tmp_path, monkeypatch):
    import sys

    from eval import run_long_memory as runner
    from eval.datasets import write_jsonl

    data = tmp_path / "data.jsonl"
    rows = build()[:16]
    write_jsonl(data, rows)
    config = RetrievalConfig(corpus_dir=tmp_path / "corpus")
    write_jsonl(config.chunks_path, list(corpus_for(rows).values()))
    monkeypatch.setattr(runner, "RetrievalConfig", lambda: config)

    def forbidden():
        raise AssertionError("offline plan must not load credentials")

    monkeypatch.setattr(runner, "load_config", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--dry-run",
            "--data",
            str(data),
            "--output-dir",
            str(tmp_path / "absent"),
        ],
    )
    runner.main()
    assert not (tmp_path / "absent").exists()
