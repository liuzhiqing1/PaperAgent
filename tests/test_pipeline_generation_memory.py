from __future__ import annotations

import json
from typing import Any

import pytest

from pipeline.memory import ResearchMemory
from pipeline.stages import GenerateStage, MemoryStage, validate_citations
from tests.support import SequenceClient as ScriptedClient
from tests.support import supported_audit

EVIDENCE = [
    {
        "paper_id": "p1",
        "chunk_id": "c1",
        "title": "Paper One",
        "section": "Method",
        "text": "The method uses verified evidence.",
    },
    {
        "paper_id": "p2",
        "chunk_id": "c2",
        "title": "Paper Two",
        "section": "Results",
        "text": "The experiment reports a verified result.",
    },
]


def nlu(**values: Any) -> dict[str, Any]:
    return {
        "intent": "new_search",
        "standalone_query": "verified method",
        "resolved_references": [],
        "constraints": [],
        "comparison_targets": [],
        **values,
    }


def reflect(**values: Any) -> dict[str, Any]:
    return {
        "sufficient": True,
        "action": "answer",
        "missing_information": "",
        "rewritten_query": "",
        "reason": "supported",
        **values,
    }


class TestCitationValidation:
    def test_valid_citations_return_stable_pairs_and_chunk_ids(self):
        result = validate_citations("One [p1/c1]. Two [p2/c2].", EVIDENCE)

        assert result["valid"] is True
        assert result["citations"] == ["c1", "c2"]
        assert result["valid_citations"] == ["c1", "c2"]
        assert result["citation_pairs"] == [("p1", "c1"), ("p2", "c2")]

    def test_missing_unknown_and_no_evidence_are_rejected_but_reuse_is_valid(self):
        missing = validate_citations("unsupported answer", EVIDENCE)
        unknown = validate_citations("claim [p9/c9]", EVIDENCE)
        duplicate = validate_citations("a [p1/c1], b [p1/c1]", EVIDENCE)
        empty = validate_citations("claim [p1/c1]", [])

        assert "answer has no evidence citation" in missing["errors"]
        assert unknown["invalid"] == [("p9", "c9")]
        assert duplicate["duplicates"] == [("p1", "c1")]
        assert "no evidence is available for a cited answer" in empty["errors"]
        assert all(
            not result["valid"] for result in (missing, unknown, empty)
        )
        assert duplicate["valid"]
        assert duplicate["citations"] == ["c1"]

    def test_malformed_or_duplicate_evidence_is_reported_not_trusted(self):
        malformed = [{"paper_id": "p1"}, EVIDENCE[0], dict(EVIDENCE[0])]

        result = validate_citations("claim [p1/c1]", malformed)

        assert result["valid"] is False
        assert "evidence item 0 requires chunk_id" in result["evidence_errors"]
        assert any("duplicate evidence identity" in error for error in result["errors"])

    def test_non_evidence_text_can_explicitly_disable_citation_requirement(self):
        result = validate_citations(
            "Please clarify the paper.", [], require_citation=False
        )

        assert result["valid"] is True
        assert result["citations"] == []


class TestGenerateStage:
    @pytest.mark.parametrize(
        ("nlu_value", "reflect_value", "route"),
        [
            (nlu(intent="meta"), reflect(), "meta"),
            (
                nlu(intent="clarification"),
                reflect(action="clarify", sufficient=False),
                "clarify",
            ),
            (
                nlu(intent="out_of_scope"),
                reflect(action="refuse", sufficient=False),
                "refuse",
            ),
        ],
    )
    def test_non_answer_routes_are_deterministic_and_need_no_citations(
        self,
        nlu_value,
        reflect_value,
        route,
    ):
        client = ScriptedClient(AssertionError("provider must not be called"))

        result = GenerateStage(client).run("question", nlu_value, reflect_value, [])

        assert result["route"] == route
        assert result["citations"] == []
        assert result["citation_validation"]["valid"] is True
        assert result["generation_attempts"] == 0
        assert client.calls == []

    def test_answer_route_requires_sufficient_nonempty_valid_evidence(self):
        client = ScriptedClient(AssertionError("provider must not be called"))
        insufficient = GenerateStage(client).run(
            "question", nlu(), reflect(sufficient=False), EVIDENCE
        )
        empty = GenerateStage(client).run("question", nlu(), reflect(), [])
        malformed = GenerateStage(client).run(
            "question", nlu(), reflect(), [{"paper_id": "p1", "chunk_id": "c1"}]
        )

        assert insufficient["fallback"] is True
        assert empty["fallback"] is True
        assert "no evidence" in empty["generation_error"]
        assert "text" in malformed["generation_error"]
        assert client.calls == []

    def test_no_client_has_evidence_extract_fallback_with_valid_citation(self):
        result = GenerateStage(None).run("请概括方法", nlu(), reflect(), EVIDENCE)

        assert result["source"] == "fallback"
        assert result["answer"].startswith("根据检索证据")
        assert result["answer"].endswith("[p1/c1]")
        assert result["citations"] == ["c1"]
        assert result["citation_validation"]["valid"] is True

    def test_model_generation_grounds_paper_claims_and_uses_chinese_default(self):
        client = ScriptedClient("该方法使用了证据 [p1/c1]", supported_audit("该方法使用了证据 [p1/c1]"))

        result = GenerateStage(client, max_evidence_chars=12).run(
            "请解释这个方法", nlu(), reflect(), EVIDENCE
        )

        assert result["source"] == "model"
        assert result["generation_attempts"] == 1
        assert result["citations"] == ["c1"]
        assert "Chinese by default" in client.calls[0][1]
        assert "Every paper-specific claim" in client.calls[0][1]
        prompt_evidence = json.loads(client.calls[0][1].split("Evidence: ", 1)[1])
        assert all(len(item["text"]) <= 12 for item in prompt_evidence)

    def test_invalid_citation_is_repaired_exactly_once(self):
        client = ScriptedClient(
            "unsupported [p9/c9]",
            "supported [p1/c1]",
            supported_audit("supported [p1/c1]"),
        )

        result = GenerateStage(client).run("question", nlu(), reflect(), EVIDENCE)

        assert result["source"] == "model_repair"
        assert result["generation_attempts"] == 2
        assert result["citations"] == ["c1"]
        assert len(client.calls) == 3
        assert "unknown citations" in client.calls[1][1]

    def test_failed_repair_never_returns_the_unsupported_model_answer(self):
        client = ScriptedClient("unsupported", "still unsupported")

        result = GenerateStage(client).run("question", nlu(), reflect(), EVIDENCE)

        assert result["fallback"] is True
        assert result["generation_attempts"] == 2
        assert result["citation_validation"]["valid"] is False
        assert result["answer"] != "still unsupported"
        assert len(client.calls) == 2

    @pytest.mark.parametrize(
        ("responses", "attempt"),
        [
            ((RuntimeError("offline"),), 1),
            (("unsupported", RuntimeError("offline")), 2),
        ],
    )
    def test_provider_failures_have_safe_fallback(self, responses, attempt):
        result = GenerateStage(ScriptedClient(*responses)).run(
            "question", nlu(), reflect(), EVIDENCE
        )

        assert result["fallback"] is True
        assert result["generation_attempts"] == attempt
        assert f"attempt {attempt}" in result["generation_error"]
        assert "RuntimeError: offline" in result["generation_error"]

    def test_invalid_configuration_and_duplicate_evidence_are_rejected(self):
        with pytest.raises(ValueError, match="positive integer"):
            GenerateStage(None, max_evidence_chars=0)
        result = GenerateStage(None).run(
            "question", nlu(), reflect(), [EVIDENCE[0], dict(EVIDENCE[0])]
        )
        assert result["fallback"] is True
        assert "duplicate evidence identity" in result["generation_error"]


class TestResearchMemory:
    def test_modes_and_configuration_are_validated(self):
        with pytest.raises(ValueError, match="memory mode"):
            ResearchMemory("unknown")
        with pytest.raises(ValueError, match="positive integer"):
            ResearchMemory(compression_token_threshold=0)
        with pytest.raises(TypeError, match="mapping"):
            ResearchMemory.from_dict([])  # type: ignore[arg-type]

    def test_off_mode_does_not_mutate_or_consume_tokens(self):
        memory = ResearchMemory("off")

        memory.update(
            user_message="Paper One",
            nlu={"resolved_references": ["Paper One"]},
            evidence=EVIDENCE,
            citations=["c1"],
        )

        assert memory.update_count == 0
        assert memory.context() == {}
        assert memory.estimated_tokens() == 0

    def test_on_mode_writes_only_traceable_fields_and_cited_evidence(self):
        memory = ResearchMemory("on", compression_token_threshold=1)
        value = nlu(
            resolved_references=["Paper One", "Invented Entity"],
            constraints=["recent results", "fabricated constraint"],
            comparison_targets=["Paper One", "Paper Two", "Unknown Paper"],
        )

        memory.update(
            user_message="Compare Paper One and Paper Two using recent results",
            nlu=value,
            evidence=EVIDENCE,
            citations=["c1", "unknown"],
        )

        assert memory.entities == ["Paper One"]
        assert memory.constraints == ["recent results"]
        assert memory.comparison_targets == ["Paper One", "Paper Two"]
        assert memory.confirmed_papers == [{"paper_id": "p1", "title": "Paper One"}]
        assert memory.citations == ["c1"]
        assert memory.verified_facts == []  # Citations alone are not audited claims.
        assert memory.compressed is False

    def test_history_and_prior_memory_are_valid_traceability_sources(self):
        memory = ResearchMemory("on", entities=["PPO paper"])

        memory.update(
            user_message="What about it?",
            nlu={
                "resolved_references": ["PPO paper", "TRPO paper"],
                "constraints": ["training stability"],
            },
            evidence=[],
            citations=[],
            traceable_context=["TRPO paper discusses training stability"],
        )

        assert memory.entities == ["PPO paper", "TRPO paper"]
        assert memory.constraints == ["training stability"]

    def test_compressed_mode_uses_threshold_instead_of_every_turn(self):
        below = ResearchMemory("compressed", compression_token_threshold=10_000)
        below.update(
            user_message="Paper One",
            nlu={"resolved_references": ["Paper One"]},
            evidence=EVIDENCE,
            citations=["c1"],
        )
        above = ResearchMemory("compressed", compression_token_threshold=1)
        above.update(
            user_message="Paper One",
            nlu={"resolved_references": ["Paper One"]},
            evidence=EVIDENCE,
            citations=["c1"],
        )

        assert below.compressed is False
        assert below.compression_count == 0
        assert above.last_compression["rules_attempted"] is True
        assert above.compressed is False
        assert above.compression_count == 0
        assert above.budget_status()["over_budget"] is True

    def test_explicit_compression_deduplicates_without_discarding_unique_items(self):
        memory = ResearchMemory(
            "compressed",
            entities=["a", "b", "a"],
            constraints=["condition X", "condition X"],
            confirmed_papers=[{"paper_id": "p1", "title": "Paper One"}] * 2,
            comparison_targets=["Paper One", "Paper One"],
            unresolved_questions=["why?", "why?"],
            citations=["c1", "c1"],
            verified_facts=[{"chunk_id": "c1", "excerpt": "x" * 300}] * 2,
        )
        assert memory.compress() is True
        assert memory.entities == ["b", "a"]
        assert memory.constraints == ["condition X"]
        assert len(memory.confirmed_papers) == 1
        assert memory.comparison_targets == ["Paper One"]
        assert memory.unresolved_questions == ["why?"]
        assert memory.citations == ["c1"]
        assert len(memory.verified_facts) == 1
        assert len(memory.verified_facts[0]["excerpt"]) == 300
        assert memory.compression_count == 1
        assert memory.compress() is False
        assert memory.compression_count == 1

    def test_hard_limit_prevents_unbounded_uncompressed_lists(self):
        memory = ResearchMemory("on", hard_item_limit=2)

        memory.update(
            user_message="entity zero entity one entity two",
            nlu={"resolved_references": ["entity zero", "entity one", "entity two"]},
            evidence=[],
            citations=[],
        )

        assert memory.entities == ["entity one", "entity two"]

    def test_from_dict_restores_known_fields_and_overrides_mode(self):
        memory = ResearchMemory.from_dict(
            {"entities": ["PPO"], "update_count": 2, "unknown": "ignored"},
            mode="on",
        )

        assert memory.mode == "on"
        assert memory.entities == ["PPO"]
        assert memory.update_count == 2


class TestMemoryStage:
    def test_updates_unresolved_state_and_clears_same_question_after_answer(self):
        memory = ResearchMemory("on")
        stage = MemoryStage()

        first = stage.run(
            memory,
            user_message="Paper One limitation?",
            nlu=nlu(resolved_references=["Paper One"]),
            evidence=EVIDENCE,
            generated={"citations": []},
            reflect={"action": "clarify"},
        )
        second = stage.run(
            memory,
            user_message="Paper One limitation?",
            nlu=nlu(resolved_references=["Paper One"]),
            evidence=EVIDENCE,
            generated={"citations": ["c1"]},
            reflect={"action": "answer"},
        )

        assert first["active"]["unresolved_questions"] == ["Paper One limitation?"]
        assert second["active"]["unresolved_questions"] == []
        assert second["active"]["papers"] == [{"paper_id": "p1", "title": "Paper One"}]

    def test_rejects_invalid_generated_citation_shape(self):
        with pytest.raises(TypeError, match="citations"):
            MemoryStage().run(
                ResearchMemory("on"),
                user_message="question",
                nlu=nlu(),
                evidence=EVIDENCE,
                generated={"citations": "c1"},
                reflect={"action": "answer"},
            )


@pytest.mark.parametrize('audit', [
    {'action': 'answer', 'claims': [{'id': 1, 'kind': 'paper', 'supported': False}]},
    {'action': 'refuse', 'claims': [{'id': 1, 'kind': 'paper', 'supported': False}]},
])
def test_grounding_rejects_unsupported_or_refusal_answers(audit):
    answer = 'Accuracy is 99%. [p1/c1]'
    evidence = [{**EVIDENCE[0], 'text': 'Accuracy is 50%.'}]
    client = ScriptedClient(answer, json.dumps(audit))
    result = GenerateStage(client).run('What is the accuracy?', nlu(), reflect(), evidence)
    assert result['fallback'] is True
    assert result['grounding_validation']['failure_type'] == 'evidence'
    assert result['citations'] == []
    assert '99%' not in result['answer']
    assert len(client.calls) == 2  # A negative factual verdict is not retried.


def test_grounding_detects_original_claim_without_a_citation():
    answer = 'Accuracy is 50%. [p1/c1]\nIt is best on every benchmark.'
    audit = {'action': 'answer', 'claims': [
        {'id': 1, 'kind': 'paper', 'supported': True},
        {'id': 2, 'kind': 'paper', 'supported': True},
    ]}
    result = GenerateStage(ScriptedClient(answer, json.dumps(audit))).run(
        'question', nlu(), reflect(), EVIDENCE,
    )
    assert result['fallback']
    assert 'no citation in the original answer' in result['generation_error']


@pytest.mark.parametrize('audit_responses', [
    [RuntimeError('audit unavailable')],
    ['not json', 'still not json'],
    [json.dumps({'action': 'answer', 'claims': [{'id': 99, 'kind': 'paper', 'supported': True}]})] * 2,
    [json.dumps({'action': 'answer', 'claims': []})] * 2,
    [json.dumps({'action': 'answer', 'claims': [{'id': 1, 'kind': 'paper', 'supported': True}] * 2})] * 2,
])
def test_grounding_fails_closed_on_errors_missing_duplicate_or_unknown_ids(audit_responses):
    client = ScriptedClient('Supported [p1/c1]', *audit_responses)
    result = GenerateStage(client).run('question', nlu(), reflect(), EVIDENCE)
    assert result['fallback']
    assert 'error' in result['grounding_validation']
    assert all(stage == 'Grounding' for stage, _ in client.calls[1:])


def test_repaired_answer_still_requires_grounding():
    answer = 'Unsupported assertion [p1/c1]'
    audit = {'action': 'answer', 'claims': [{'id': 1, 'kind': 'paper', 'supported': False}]}
    client = ScriptedClient('Unknown [p9/c9]', answer, json.dumps(audit))
    result = GenerateStage(client).run('question', nlu(), reflect(), EVIDENCE)
    assert result['fallback']
    assert result['generation_attempts'] == 2
    assert client.calls[-1][0] == 'Grounding'


@pytest.mark.parametrize('repair_citation', [False, True])
def test_grounding_checks_current_claim_without_importing_unrelated_history(repair_citation):
    previous = 'The method improves factuality. It always retrieves exactly five passages.'
    answer = 'The earlier claim about factuality is supported by the abstract [p1/c1].'
    evidence = [{**EVIDENCE[0], 'text': 'The method improves factuality.'}]
    responses = (['A draft with a bad citation [p1/missing].'] if repair_citation else [])
    client = ScriptedClient(*responses, answer, supported_audit(answer))
    result = GenerateStage(client).run(
        'Where does the paper support your answer?', nlu(standalone_query=previous), reflect(), evidence,
        history=[{'role': 'assistant', 'content': previous}],
    )
    assert result['answer'] == answer
    assert previous in client.calls[0][1]  # Generation still needs the earlier target.
    stage, audit_prompt = client.calls[-1]
    assert stage == 'Grounding'
    assert 'exactly five passages' not in audit_prompt
    assert answer in audit_prompt
    assert 'The method improves factuality.' in audit_prompt
    assert 'Where does the paper support your answer?' in audit_prompt


def test_audit_ids_preserve_markdown_and_citations_without_model_copying():
    answer = '### Self-RAG\n\n**Self-RAG** uses **reflection tokens** [p1/c1].'
    audit = {'action': 'answer', 'claims': [
        {'id': 1, 'kind': 'paper', 'supported': True},
    ]}
    client = ScriptedClient(answer, json.dumps(audit))
    result = GenerateStage(client).run('Self-RAG?', nlu(), reflect(), EVIDENCE)
    assert result['answer'] == answer
    assert result['grounding_validation']['valid']
    assert result['grounding_validation']['parse_attempts'] == 1
    assert len(client.calls) == 2
    assert result['grounding_validation']['claims'][0]['text'] == answer
    memory = ResearchMemory(mode='on')
    MemoryStage(None).run(memory, user_message='Self-RAG?', nlu=nlu(), evidence=EVIDENCE,
                          generated=result, reflect=reflect())
    assert len(memory.verified_facts) == 1
    assert memory.verified_facts[0]['source_chunk_ids'] == ['c1']
    assert memory.verified_facts[0]['text'] == answer


def test_omitted_unit_is_format_error_and_existing_repair_must_cover_every_unit():
    answer = 'First [p1/c1].\nSecond [p2/c2].'
    incomplete = json.dumps({'action': 'answer', 'claims': [{'id': 1, 'kind': 'paper', 'supported': True}]})
    client = ScriptedClient(answer, incomplete, supported_audit(answer))
    result = GenerateStage(client).run('question', nlu(), reflect(), EVIDENCE)
    assert result['grounding_validation']['valid']
    assert result['grounding_validation']['parse_attempts'] == 2
    assert 'omitted answer unit IDs: [2]' in client.calls[-1][1]

    failed = GenerateStage(ScriptedClient(answer, incomplete, incomplete)).run(
        'question', nlu(), reflect(), EVIDENCE,
    )
    assert failed['grounding_validation']['failure_type'] == 'format'
    assert failed['draft_answer'] == answer
    assert '格式不完整' in failed['answer']
    assert failed['citations'] == []


@pytest.mark.parametrize('supported', [True, False])
def test_heading_and_cited_explanation_are_audited_together_without_bypassing_support(supported):
    answer = '**The method uses evidence**\n\nThe method uses verified evidence [p1/c1].'
    audit = json.dumps({'action': 'answer', 'claims': [
        {'id': 1, 'kind': 'paper', 'supported': supported, 'reason': '' if supported else 'Heading is unsupported'}
    ]})
    client = ScriptedClient(answer, audit)
    result = GenerateStage(client).run('method?', nlu(), reflect(), EVIDENCE)
    prompt = client.calls[-1][1]
    units = json.loads(prompt.split('Answer units: ', 1)[1].split('\nEvidence:', 1)[0])
    assert units == [{'id': 1, 'text': answer, 'citations': [['p1', 'c1']]}]
    assert result['grounding_validation']['valid'] is supported
    if supported:
        assert result['answer'] == answer
    else:
        assert result['draft_answer'] == answer
        assert result['citations'] == []


def test_trailing_heading_remains_an_audited_unit():
    from pipeline.stages import _audit_units
    answer = 'Supported [p1/c1].\n\n## An unsupported extra claim'
    units = _audit_units(answer)
    assert len(units) == 2
    assert units[1]['text'] == '## An unsupported extra claim'
    assert units[1]['citations'] == []


def test_generation_uses_selected_evidence_but_audit_still_receives_all_passages():
    answer = 'The method uses evidence [p1/c1].'
    client = ScriptedClient(answer, supported_audit(answer))
    result = GenerateStage(client).run('method?', nlu(), reflect(evidence_ids=['c1']), EVIDENCE)
    assert result['grounding_validation']['valid']
    draft = json.loads(client.calls[0][1].split('Evidence: ', 1)[1])
    audit = json.loads(client.calls[1][1].split('Evidence: ', 1)[1])
    assert [p['citation'] for p in draft] == ['[p1/c1]']
    assert [p['citation'] for p in audit] == ['[p1/c1]', '[p2/c2]']


def test_generation_cannot_cite_a_passage_excluded_from_its_input():
    answer = 'Unseen result [p2/c2].'
    client = ScriptedClient(answer, answer)
    result = GenerateStage(client).run('method?', nlu(), reflect(evidence_ids=['c1']), EVIDENCE)
    assert result['citation_validation']['valid'] is False
    assert result['citations'] == []
    assert all(stage == 'Generate' for stage, _ in client.calls)
