"""Synthetic multi-turn checks with a context-sensitive model double.

The double reads the prompts actually passed to Reflect/Generate. It asks for
clarification when the target answer is missing and refuses unsupported claims.
Consequently these scenarios reproduce the original bug if context is removed;
they do not simply return a pre-scripted successful answer for every call.
"""

import json
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from agent import AgentState
from pipeline.orchestrator import ResearchPipeline
from tests.support import WEB_HEADERS as HEADERS
from tests.support import FakeSearcher, allow_guard
from tests.support import wait_web_job as wait_job
from web.app import create_app
from web.store import dumps


def json_field(prompt, label):
    return json.JSONDecoder().raw_decode(prompt.split(label + ": ", 1)[1])[0]


def record(index, suffix):
    name = f"Method {index}-{suffix}"
    return {
        "paper_id": f"p{index}-{suffix}", "chunk_id": f"c{index}-{suffix}",
        "title": f"Synthetic Study {index}-{suffix}", "section": "Methods",
        "text": f"{name} uses signal T{suffix} for conditional retrieval.",
        "source": f"fixture://{index}-{suffix}", "chunk_index": 0,
    }


def answer_message(records):
    body = "\n".join(f"{r['text']} [{i}]" for i, r in enumerate(records, 1))
    refs = "\n".join(f"[{i}] {r['title']}" for i, r in enumerate(records, 1))
    return {"role": "assistant", "content": body + "\n\n参考文献\n" + refs}


def scenario(layout, suffix):
    first, second = record(1, suffix), record(2, suffix)
    history = [{"role": "user", "content": "介绍这个方法"}, answer_message([first])]
    targets = [first]
    question = "论文中具体哪部分支持这个回答？"
    if layout == "paraphrase":
        question = "你这些结论在原文哪儿？请给出支持它们的内容。"
    elif layout == "numbered_reference":
        history[-1] = answer_message([first, second])
        targets, question = [second], "参考文献 [2] 的哪些内容支持刚才的第二个结论？"
    elif layout == "renumbered_reference":
        history += [{"role": "user", "content": "介绍另一个方法"}, answer_message([second])]
        targets, question = [second], "刚才的 [1] 具体支持了哪句话？"
    elif layout == "intervening_topic":
        history += [{"role": "user", "content": "RAG 是什么？"},
                    {"role": "assistant", "content": "RAG 是检索增强生成。"}]
        question = f"前面关于 {first['title']} 的回答，论文哪里支持？"
    elif layout == "comparison":
        history[-1] = answer_message([first, second])
        targets, question = [first, second], "你比较这两种方法时，两边各有什么原文依据？"
    elif layout == "english":
        question = "Which section and passage support your previous answer?"
    elif layout == "new_question":
        targets = [second]
        question = f"Find evidence for this statement: {second['text']}"
    return {"history": history, "question": question, "targets": targets, "records": [first, second],
            "intent": "new_search" if layout == "new_question" else "follow_up"}


class ContextCheckingModel:
    def __init__(self, case):
        self.case = case
        self.calls = []
        self.last_action = None

    def complete(self, stage, prompt):
        self.calls.append((stage, prompt))
        case = self.case
        if stage == "Guardrails":
            return dumps(allow_guard('asking for paper evidence'))
        if stage == "NLU":
            # Deliberately retain the incomplete rewrite from the reported failure.
            # Downstream stages must still receive the question's conversational referent.
            return dumps({"intent": case["intent"], "knowledge_mode": "paper",
                          "standalone_query": case.get("rewritten_query", "Which part of the paper supports that answer?"),
                          "needs_retrieval": True, "reason": "evidence follow-up",
                          "resolved_references": case.get("resolved_references", []), "constraints": [], "comparison_targets": []})
        if stage in {"Reflect", "Generate"}:
            context = json_field(prompt, "Conversation context") if "Conversation context: " in prompt else {}
            evidence = json_field(prompt, "Evidence")
            available = json.dumps(context, ensure_ascii=False)
            targets_identified = all(r["text"] in available for r in case["targets"])
            supported = [r for r in case["targets"] if any(e["text"] == r["text"] for e in evidence)]
            if stage == "Reflect":
                final_attempt = "Retrieval attempt: 2 of 2" in prompt
                if not targets_identified:
                    action, missing = "clarify", "请指出需要核对的原回答或具体论断。"
                elif len(supported) == len(case["targets"]):
                    action, missing = "answer", ""
                elif not final_attempt:
                    action, missing = "retrieve_again", "a supporting passage for the referenced claim"
                elif supported:
                    action, missing = "partial_answer", "部分旧论断未找到原文支持。"
                else:
                    action, missing = "refuse", "旧论断没有原文支持。"
                self.last_action = action
                return dumps({"action": action, "sufficient": action == "answer", "missing_information": missing,
                              "rewritten_query": "supporting passage for conditional retrieval" if action == "retrieve_again" else "",
                              "answerable_information": "explain the supported claim" if action == "partial_answer" else "",
                              "reason": "check target statements against current evidence"})
            assert targets_identified, "Generate lost the target answer after Reflect"
            lines = [f"Methods 中的原文：“{r['text']}”支持前面的这项论断 [{r['paper_id']}/{r['chunk_id']}]"
                     for r in supported]
            if self.last_action == "partial_answer":
                lines.append("其余旧论断未找到原文支持。")
            return "\n".join(lines)
        if stage == "Grounding":
            assert json_field(prompt, "Question") == case["question"]
            assert "Conversation context:" not in prompt
            units, evidence = json_field(prompt, "Answer units"), json_field(prompt, "Evidence")
            claims = []
            for unit in units:
                supported = any(e["text"] in unit["text"] and e["citation"] in unit["text"] for e in evidence)
                kind = "paper" if unit["citations"] else "limitation"
                claims.append({"id": unit["id"], "kind": kind, "supported": supported if kind == "paper" else True})
            return dumps({"action": self.last_action, "claims": claims})
        raise AssertionError(f"Unexpected model call: {stage}")


LAYOUTS = ["direct", "paraphrase", "numbered_reference", "renumbered_reference",
           "intervening_topic", "comparison", "english", "new_question"]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("memory_mode", ["off", "on", "compressed"])
def test_synthetic_evidence_followups_preserve_targets(layout, memory_mode):
    case = scenario(layout, LAYOUTS.index(layout) + 10)
    model = ContextCheckingModel(case)
    state = AgentState(messages=case["history"].copy(), memory_mode=memory_mode)
    result = ResearchPipeline(client=model, searcher=FakeSearcher([case["records"]])).run(case["question"], state)
    assert result.action == "answer"
    assert result.trace.status == "ok"
    assert {r["paper_id"] for r in result.references} == {r["paper_id"] for r in case["targets"]}
    for target in case["targets"]:
        assert target["text"] in result.answer
    assert "Methods" in result.answer
    assert "请补充" not in result.answer
    for name, prompt in model.calls:
        if name in {"Reflect", "Generate"}:
            context = json_field(prompt, "Conversation context")
            assert context["history"] == ([] if case["intent"] == "new_search" else case["history"])
            assert context["user_message"] == case["question"]


@pytest.mark.parametrize("variant", ["retry", "unsupported", "partial", "missing_target", "empty_index", "old_target_outside_window"])
def test_synthetic_evidence_boundaries(variant):
    case = scenario("comparison" if variant == "partial" else "direct", 92)
    first, second = case["records"]
    batches = [[second], [first, second]] if variant == "retry" else [[second]]
    expected = "answer" if variant == "retry" else "partial_answer" if variant == "partial" else "refuse"
    if variant == "missing_target":
        case["history"] = []
        expected = "clarify"
    if variant == "old_target_outside_window":
        case["history"] += [{"role": role, "content": "RAG 背景知识"}
                            for _ in range(4) for role in ("user", "assistant")]
        expected = "clarify"
    if variant == "empty_index":
        batches = [[], []]
    model = ContextCheckingModel(case)
    state = AgentState(messages=case["history"].copy())
    result = ResearchPipeline(client=model, searcher=FakeSearcher(batches)).run(case["question"], state)
    assert result.action == expected
    if expected in {"refuse", "clarify"}:
        assert result.references == []
        assert not state.research_memory["facts"]
        assert all(stage != "Generate" for stage, _ in model.calls)
    if expected == "clarify":
        assert "具体论断" in result.answer
    if variant == "partial":
        assert [r["paper_id"] for r in result.references] == [second["paper_id"]]
        assert "未找到原文支持" in result.answer
    if variant == "retry":
        contexts = [json_field(p, "Conversation context") for s, p in model.calls if s == "Reflect"]
        assert len(contexts) == 2 and contexts[0] == contexts[1]


def test_web_restored_evidence_followup_keeps_private_context_out_of_response(tmp_path):
    case = scenario("renumbered_reference", 44)
    models = []

    def factory(config):
        model = ContextCheckingModel(case)
        models.append(model)
        return ResearchPipeline(config, client=model, searcher=FakeSearcher([case["records"]]))

    config = {"model": "deepseek-flash", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    root = tmp_path / "data"
    with TestClient(create_app(config, root, pipeline_factory=factory), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        private = asdict(AgentState(messages=case["history"], turn_count=2))
        with client.app.state.workspace.store.connect() as db:
            db.execute("UPDATE sessions SET state=? WHERE id=?", (dumps(private), sid))
    with TestClient(create_app(config, root, pipeline_factory=factory), headers=HEADERS) as client:
        job = wait_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": case["question"]}).json())
        assert job["status"] == "completed"
        assert job["result"]["action"] == "answer"
        assert job["result"]["references"][0]["paper_id"] == case["targets"][0]["paper_id"]
        assert "history" not in dumps(job["result"])
        assert "Conversation context" not in dumps(job["result"])
    assert len(models) == 1


def test_follow_up_recalls_old_paper_claim_without_sending_unrelated_memory():
    from pipeline.memory import ResearchMemory

    case = scenario('direct', 103)
    first, second = case['records']
    case['history'] += [{'role': role, 'content': 'A recent unrelated RAG explanation'}
                        for _ in range(4) for role in ('user', 'assistant')]
    case['rewritten_query'] = f"Which passages in {first['title']} support the earlier conclusion?"
    case['resolved_references'] = [first['title']]
    memory = ResearchMemory(mode='on', confirmed_papers=[
        {'paper_id': p['paper_id'], 'title': p['title']} for p in (first, second)
    ], verified_facts=[
        {'id': f'f{i}', 'text': p['text'], 'kind': 'audited_claim', 'source_paper_ids': [p['paper_id']],
         'source_chunk_ids': [p['chunk_id']], 'created_turn': 1, 'last_used_turn': 1}
        for i, p in enumerate((first, second))
    ])
    model = ContextCheckingModel(case)
    state = AgentState(messages=case['history'].copy(), research_memory=memory.to_dict(), memory_mode='on')
    result = ResearchPipeline(client=model, searcher=FakeSearcher([case['records']])).run(case['question'], state)
    assert result.action == 'answer'
    assert first['text'] in result.answer
    contexts = [json_field(prompt, 'Conversation context') for stage, prompt in model.calls
                if stage in ('Reflect', 'Generate')]
    assert len(contexts) == 2 and contexts[0] == contexts[1]
    assert contexts[0]['history'] == case['history'][-6:]
    assert contexts[0]['recalled_facts'] == [{'text': first['text'], 'source_paper_ids': [first['paper_id']]}]
    assert second['text'] not in dumps(contexts[0])
