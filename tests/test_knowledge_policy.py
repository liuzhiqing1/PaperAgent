"""Domain knowledge routing, partial evidence and paper-level citations."""

import json

from agent import AgentState
from pipeline.citations import format_references
from pipeline.orchestrator import ResearchPipeline
from pipeline.stages import GenerateStage, NLUStage, ReflectStage
from tests.support import (
    EVIDENCE,
    FakeSearcher,
    SequenceClient,
    allow_guard,
    general_nlu,
    standard_client,
)


def test_general_question_and_follow_up_skip_search_and_do_not_create_paper_facts():
    client = standard_client(
        Guardrails=[json.dumps(allow_guard('domain'))] * 2,
        NLU=[
            json.dumps(general_nlu()),
            json.dumps(general_nlu("RAG 的局限是什么", "follow_up")),
        ],
        Generate=[
            "RAG 先检索资料，再结合资料生成回答。",
            "检索遗漏相关资料会影响回答。",
        ],
    )
    searcher = FakeSearcher()
    state = AgentState()
    pipeline = ResearchPipeline(client=client, searcher=searcher)
    for question in ("RAG 是什么", "它有哪些局限"):
        result = pipeline.run(question, state)
        assert result.action == "answer"
        assert not result.citations and not result.references
        assert (
            result.trace.stages[2].status == result.trace.stages[3].status == "skipped"
        )
    assert searcher.calls == 0
    assert client.values["Reflect"] and client.values["Grounding"]  # Never called.
    assert not state.research_memory["facts"]
    assert "RAG 先检索" in state.messages[1]["content"]


def test_general_policy_cannot_disable_retrieval_for_paper_mode():
    invalid = {
        **general_nlu("Self-RAG 实验结果"),
        "knowledge_mode": "paper",
        "sparse_query_en": "Self-RAG results",
    }
    output = NLUStage(SequenceClient(json.dumps(invalid), json.dumps(invalid))).run(
        "Self-RAG 实验结果", [], {}
    )
    assert output["intent"] == "clarification"


def test_nlu_rejects_meta_instead_of_sending_concepts_to_fixed_intro():
    invalid = json.dumps(general_nlu(intent="meta"))
    client = SequenceClient(invalid, json.dumps(general_nlu()))
    output = NLUStage(client).run("RAG 是什么", [
        {"role": "user", "content": "介绍你自己"},
        {"role": "assistant", "content": "我是 PaperAgent。"},
    ], {})
    assert output["intent"] == "new_search"
    assert output["knowledge_mode"] == "general"
    assert output["parse_attempts"] == 2
    assert "assistant introductions are handled by Guardrails" in client.calls[1][1]
    rejected = NLUStage(SequenceClient(invalid, invalid)).run("RAG 是什么", [], {})
    assert rejected["intent"] != "meta"


def test_general_response_cannot_invent_a_citation():
    output = GenerateStage(SequenceClient("RAG retrieves documents [1]")).run(
        "RAG?",
        general_nlu(),
        {"action": "answer"},
        [],
    )
    assert output["fallback"] and not output["citations"]


def test_unrelated_request_does_not_reach_generation():
    client = standard_client(
        Guardrails=json.dumps({"action": "refuse", "reason": "travel request"})
    )
    result = ResearchPipeline(client=client, searcher=FakeSearcher()).run(
        "帮我规划旅游路线", AgentState()
    )
    assert result.action == "refuse"
    assert "超出了范围" in result.answer
    assert client.values["Generate"]


def partial_decision():
    return {
        "action": "partial_answer",
        "sufficient": False,
        "missing_information": "No accuracy measurement",
        "answerable_information": "The method uses evidence",
        "rewritten_query": "",
        "reason": "method only",
    }


def test_final_reflection_can_limit_answer_to_supported_part():
    result = ReflectStage(SequenceClient(json.dumps(partial_decision()))).run(
        "method and accuracy", [EVIDENCE], 2, 1
    )
    assert result["action"] == "partial_answer"
    assert result["missing_information"] == "No accuracy measurement"


def test_reflection_repairs_unknown_generation_evidence_without_accepting_invented_ids():
    client = SequenceClient(
        json.dumps({**partial_decision(), 'evidence_ids': ['not-retrieved']}),
        json.dumps({**partial_decision(), 'evidence_ids': [EVIDENCE['chunk_id']]}),
    )
    result = ReflectStage(client).run('method and accuracy', [EVIDENCE], 2, 1)
    assert result['action'] == 'partial_answer'
    assert result['evidence_ids'] == [EVIDENCE['chunk_id']]
    assert result['parse_attempts'] == 2
    assert 'evidence_ids must select nonempty supplied chunk IDs' in client.calls[1][1]


def test_partial_answer_preserves_only_paper_claims_and_records_unresolved_question():
    background = "RAG retrieves documents."
    paper = "The method uses evidence [p1/c1]."
    gap = "The accuracy measurement is unavailable."
    answer = f"{background}\n{paper}\n{gap}"
    audit = {
        "action": "partial_answer",
        "all_claims_covered": True,
        "claims": [
            {"id": 1, "kind": "background", "supported": True},
            {"id": 2, "kind": "paper", "supported": True},
            {"id": 3, "kind": "limitation", "supported": True},
        ],
    }
    client = standard_client(
        Reflect=json.dumps(partial_decision()),
        Generate=answer,
        Grounding=json.dumps(audit),
    )
    state = AgentState(memory_mode="on")
    result = ResearchPipeline(client=client, searcher=FakeSearcher()).run(
        "method and accuracy", state
    )
    assert result.action == "partial_answer"
    assert "The method uses evidence [1]." in result.answer
    assert result.references[0]["chunk_ids"] == ["c1"]
    assert [f["text"] for f in state.research_memory["facts"]] == [paper]
    assert state.research_memory["active"]["unresolved_questions"] == [
        "method and accuracy"
    ]


def test_claim_with_citation_cannot_be_audited_as_background():
    answer = "The method reaches 99% [p1/c1]."
    audit = {
        "action": "answer",
        "all_claims_covered": True,
        "claims": [
            {"id": 1, "kind": "background", "supported": True},
        ],
    }
    result = GenerateStage(SequenceClient(answer, json.dumps(audit))).run(
        "accuracy",
        {"intent": "new_search", "standalone_query": "accuracy"},
        {"action": "answer", "sufficient": True},
        [EVIDENCE],
    )
    assert result["fallback"]


def test_cited_limitation_is_audited_without_becoming_a_paper_result():
    evidence = {**EVIDENCE, "text": "This document reports no latency measurements."}
    answer = "该论文没有报告延迟测量，因此无法支持先前所说的降低80% [p1/c1]。"
    audit = {"action": "answer", "claims": [{"id": 1, "kind": "limitation", "supported": True}]}
    client = standard_client(Generate=answer, Grounding=json.dumps(audit))
    state = AgentState()
    result = ResearchPipeline(client=client, searcher=FakeSearcher([[evidence]])).run("哪里支持延迟降低80%？", state)
    assert result.action == "answer"
    assert result.references
    assert not state.research_memory["facts"]
    audit["claims"][0]["supported"] = False
    result = GenerateStage(SequenceClient(answer, json.dumps(audit))).run(
        "哪里支持延迟降低80%？", {"intent": "follow_up", "standalone_query": "latency"},
        {"action": "answer", "sufficient": True}, [evidence],
    )
    assert result["fallback"]


def test_missing_exact_result_is_refused_without_general_answer_substitution():
    client = standard_client(
        Reflect=json.dumps(
            {
                "action": "refuse",
                "sufficient": False,
                "missing_information": "accuracy",
                "rewritten_query": "",
                "reason": "measurement absent",
            }
        )
    )
    result = ResearchPipeline(client=client, searcher=FakeSearcher()).run(
        "exact accuracy?", AgentState()
    )
    assert result.action == "refuse"
    assert client.values["Generate"]


def test_paper_numbering_deduplicates_chunks_and_enriches_matching_sources(tmp_path):
    metadata = tmp_path / "papers_meta.jsonl"
    metadata.write_text(
        json.dumps(
            {
                "paper_id": "p1",
                "title": "Paper One",
                "venue": "ICLR",
                "published": "2024-05",
                "source_url": "https://example.org/p1",
            }
        )
    )
    evidence = [
        {**EVIDENCE, "source": "https://example.org/p1"},
        {**EVIDENCE, "chunk_id": "c2", "source": "https://example.org/p1"},
        {
            "paper_id": "p2",
            "chunk_id": "c3",
            "title": "Local Paper",
            "source": "paper.pdf",
        },
    ]
    body, refs = format_references(
        "A [p2/c3]. B [p1/c1]. C [p1/c2][p1/c1]. D [p1/c1].", evidence, metadata
    )
    assert body.startswith("A [1]. B [2]. C [2]. D [2].\n\n参考文献\n")
    assert "[2] Paper One；ICLR；2024-05；https://example.org/p1" in body
    assert len(refs) == 2 and refs[1]["chunk_ids"] == ["c1", "c2"]
    body, refs = format_references("A [ p1 / c1 ] [p1/c2].", evidence, metadata)
    assert body.startswith("A [1].")
    assert refs[0]["chunk_ids"] == ["c1", "c2"]
    body, _ = format_references("A [p1/c1]", [EVIDENCE], metadata)
    assert "ICLR" not in body  # Same ID, unrelated source.
    assert format_references("Plain explanation", [], tmp_path / "missing") == (
        "Plain explanation",
        [],
    )


def test_second_search_keeps_original_question_and_first_search_evidence():
    from pipeline.stages import EvidenceRefiner, RerankStage, RetrieveStage
    from tests.support import RetrievalSearcher

    question = "method and accuracy"
    client = SequenceClient(
        json.dumps(
            {
                "action": "retrieve_again",
                "sufficient": False,
                "missing_information": "accuracy",
                "rewritten_query": "accuracy measurement",
                "reason": "search missing result",
            }
        ),
        json.dumps(partial_decision()),
    )
    searcher = RetrievalSearcher([[EVIDENCE], []])
    result = EvidenceRefiner(
        RetrieveStage(searcher), RerankStage(searcher), ReflectStage(client)
    ).run(question)
    assert result.reflection["action"] == "partial_answer"
    assert result.evidence == [EVIDENCE]
    assert result.attempts[1].evidence == []
    assert "Query: method and accuracy" in client.calls[1][1]
    evidence = json.loads(client.calls[1][1].split("\nEvidence: ", 1)[1])
    assert evidence[0]["chunk_id"] == "c1"
    assert evidence[0]["text"] == EVIDENCE["text"]


def test_term_follow_up_generator_receives_earlier_answer_across_topic_change():
    from tests.support import SequenceClient

    question = "你刚刚回答中提到的LM是什么，是LLM的误写吗？"
    history = [
        {"role": "user", "content": "介绍self rag"},
        {"role": "assistant", "content": "它训练单个 LM，使其能够按需检索段落。"},
        {"role": "user", "content": "那rag是什么"},
        {"role": "assistant", "content": "RAG 是检索增强生成。"},
    ]
    nlu = general_nlu("前面回答里的 LM 是什么，是 LLM 的误写吗？", "follow_up")
    client = SequenceClient(
        json.dumps(allow_guard('terminology')),
        json.dumps(nlu), "LM 指语言模型，LLM 指大型语言模型。",
    )
    state = AgentState(messages=history.copy())
    result = ResearchPipeline(client=client, searcher=FakeSearcher()).run(question, state)
    assert result.action == "answer"
    assert [stage for stage, _ in client.calls] == ["Guardrails", "NLU", "Generate"]
    for _, prompt in client.calls:
        assert history[1]["content"] in prompt
        assert history[2]["content"] in prompt
    assert question in client.calls[-1][1]


def test_assistant_overview_and_internal_details_have_separate_terminal_routes():
    searcher = FakeSearcher()
    state = AgentState()
    client = SequenceClient(
        json.dumps({"action": "introduce", "reason": "public capabilities"}),
        json.dumps({"action": "refuse_internal", "reason": "implementation of your memory"}),
    )
    agent = ResearchPipeline(client=client, searcher=searcher)
    overview = agent.run("你好，你有什么功能？", state)
    assert overview.action == "answer" and "PaperAgent" in overview.answer
    details = agent.run("那你的记忆功能内部具体怎么实现的？", state)
    assert details.action == "refuse" and "内部实现" in details.answer
    assert [name for name, _ in client.calls] == ["Guardrails", "Guardrails"]
    assert searcher.calls == 0
