"""Reduced stage inputs must retain attribution and older conversational facts."""

from copy import deepcopy

from pipeline.prompt_context import nlu_memory, question_context, scope_memory


def test_recent_fact_text_is_referenced_without_mutating_memory_or_losing_sources():
    memory = {"active": {"papers": [{"paper_id": "p", "title": "Paper One"}],
                         "constraints": ["2024"], "citations": ["c1"]},
              "facts": [{"text": "Only under X, the score is 34%. [p/c1]",
                         "source_paper_ids": ["p"], "source_chunk_ids": ["c1"]}],
              "summary": [{"text": "An older result is not significant.", "source_paper_ids": ["p"]}]}
    history = [{"role": "assistant", "content": "Only under X, the score is 34%. [1]\n参考文献\n[1] Paper One"}]
    before = deepcopy((memory, history))
    projected = nlu_memory(memory, history)
    assert projected["facts"] == [{"history_message": 0, "source_paper_ids": ["p"], "source_chunk_ids": ["c1"]}]
    assert projected["summary"] == memory["summary"]
    assert (memory, history) == before
    scoped = scope_memory(memory)
    assert scoped == {"papers": memory["active"]["papers"], "constraints": ["2024"]}


def test_negation_numbers_and_paper_attribution_cannot_be_deduplicated_away():
    fact = {"text": "Not significant at 34%. [p/c1]", "source_paper_ids": ["p"], "source_chunk_ids": ["c1"]}
    memory = {"active": {"papers": [{"paper_id": "p", "title": "Paper One"}]}, "facts": [fact]}
    for content in ("Significant at 34%. [p/c1]", "Not significant at 35%. [p/c1]",
                    "Not significant at 34%. [other/c1]"):
        assert nlu_memory(memory, [{"role": "assistant", "content": content}])["facts"] == [fact]
    assert nlu_memory(memory, [{"role": "user", "content": fact["text"]}])["facts"] == [fact]
    assert nlu_memory(memory, [{"role": "assistant", "content": fact["text"]}])["facts"][0]["history_message"] == 0


def test_independent_question_does_not_send_previous_topics_downstream():
    history = [{"role": "assistant", "content": "An unrelated earlier answer"}]
    context = question_context('What does Paper Two measure?', history, nlu={'intent': 'new_search'})
    assert context == {'user_message': 'What does Paper Two measure?', 'history': []}
    assert history[0]['content'] == 'An unrelated earlier answer'


def test_follow_up_recalls_only_resolved_papers_and_keeps_qualifiers():
    history = [{"role": "assistant", "content": "Recent discussion of AgentBench"}]
    memory = {'active': {'papers': [{'paper_id': 'selfrag', 'title': 'Self-RAG: Learning to Retrieve'},
                                    {'paper_id': 'agentbench', 'title': 'AgentBench'}]},
              'facts': [{'text': 'Not a universal upper bound: training was limited to 150k. [selfrag/c1]',
                         'source_paper_ids': ['selfrag'], 'source_chunk_ids': ['c1']},
                        {'text': 'An unrelated benchmark result.', 'source_paper_ids': ['agentbench']}],
              'summary': []}
    before = deepcopy(memory)
    nlu = {'intent': 'follow_up', 'resolved_references': ['Self-RAG'],
           'standalone_query': 'Self-RAG training data limit?'}
    context = question_context('What was its limit?', history, nlu=nlu, memory=memory)
    assert context['history'] == history
    assert context['recalled_facts'] == [{'text': 'Not a universal upper bound: training was limited to 150k.',
                                         'source_paper_ids': ['selfrag']}]
    assert context['recalled_papers'] == memory['active']['papers'][:1]
    assert memory == before
    assert 'recalled_facts' not in question_context('it?', history, nlu=nlu, memory={})


def test_recall_does_not_send_a_claim_already_present_in_the_recent_answer_twice():
    memory = {'active': {'papers': [{'paper_id': 'p', 'title': 'Paper One'}]},
              'facts': [{'text': 'Only under X. [p/c1]', 'source_paper_ids': ['p']}], 'summary': []}
    history = [{'role': 'assistant', 'content': 'Only under X. [1]\n[1] Paper One'}]
    nlu = {'intent': 'follow_up', 'resolved_references': ['Paper One'], 'standalone_query': 'Paper One under X?'}
    context = question_context('What was the condition?', history, nlu=nlu, memory=memory)
    assert context['history'] == history
    assert 'recalled_facts' not in context


def test_old_paper_is_resolved_from_registry_after_active_focus_changed():
    memory = {'active': {'papers': [{'paper_id': 'other', 'title': 'Other Work'}]}, 'facts': [],
              'summary': [{'text': 'Training was limited to 150k, not a general upper bound.',
                           'source_paper_ids': ['selfrag']}]}
    nlu = {'intent': 'follow_up', 'standalone_query': 'Self-RAG: Learning to Retrieve training limit?',
           'resolved_references': ['Self-RAG: Learning to Retrieve']}
    context = question_context('What was its limit?', [], nlu=nlu, memory=memory,
                               paper_titles={'selfrag': 'Self-RAG: Learning to Retrieve'})
    assert context['recalled_facts'] == memory['summary']
    assert context['recalled_papers'] == [{'paper_id': 'selfrag', 'title': 'Self-RAG: Learning to Retrieve'}]
