import json

import pytest

from eval.compare_sparse_queries import summarize, translate_query
from pipeline.stages import (
    EvidenceRefiner,
    NLUStage,
    ReflectStage,
    RerankStage,
    RetrieveStage,
)
from pipeline.trace import TurnTrace
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.query import english_sparse_query
from tests.support import RetrievalSearcher as FakeSearcher
from tests.support import SequenceClient as ScriptedClient
from tests.support import record


@pytest.mark.parametrize('translation', [None, '', 'WebArena 如何复现',
    'Benchmark reproducibility', 'WebArena reproducibility in 2026'])
def test_invalid_english_query_is_rejected(translation):
    with pytest.raises(ValueError):
        english_sparse_query('WebArena 如何保证可复现性？', translation)


def test_english_query_preserves_names_numbers_and_original_english():
    query = 'GPT-4 在 WebArena 的 2024 年实验中是否超过基线？'
    translated = 'Did GPT-4 exceed the baseline in the 2024 WebArena experiments?'
    assert english_sparse_query(query, translated) == translated
    with pytest.raises(ValueError):
        english_sparse_query(query, translated.replace('2024', '2025'))
    assert english_sparse_query('WebArena reproducibility?', 'invented answer') == 'WebArena reproducibility?'


def test_nlu_resolves_reference_before_translating():
    standalone = 'WebArena 如何保证可复现性？'
    translated = 'How does WebArena ensure reproducibility?'
    value = {'intent': 'follow_up', 'standalone_query': standalone, 'sparse_query_en': translated,
             'resolved_references': ['WebArena'], 'needs_retrieval': True, 'reason': 'history',
             'constraints': [], 'comparison_targets': []}
    result = NLUStage(ScriptedClient(json.dumps(value))).run(
        '它如何保证可复现性？', [{'role': 'user', 'content': '解释 WebArena'}], {},
    )
    assert result['standalone_query'] == standalone
    assert result['sparse_query_en'] == translated


def test_hybrid_queries_are_routed_independently(monkeypatch, tmp_path):
    import retrieval.hybrid_search as hybrid

    calls = []
    monkeypatch.setattr(hybrid, 'search_dense', lambda query, *a, **k: calls.append(('dense', query)) or [('c', 1)])
    monkeypatch.setattr(hybrid, 'search_sparse', lambda query, *a, **k: calls.append(('sparse', query)) or [('c', 1)])
    searcher = HybridSearcher(RetrievalConfig(corpus_dir=tmp_path))
    searcher._chunks = {'c': record('c')}
    searcher.candidates('中文语义查询', sparse_query='English lexical query')
    assert calls == [('dense', '中文语义查询'), ('sparse', 'English lexical query')]


def test_retry_uses_new_translation_and_traces_both_queries():
    class BilingualSearcher(FakeSearcher):
        def candidates(self, query, *, mode, filters, sparse_query=None):
            seen.append((query, sparse_query))
            return super().candidates(query, mode=mode, filters=filters)

    seen = []
    searcher = BilingualSearcher()
    reflection = ScriptedClient(json.dumps({
        'sufficient': False, 'action': 'retrieve_again', 'missing_information': 'setup',
        'rewritten_query': 'WebArena 环境如何配置？',
        'sparse_query_en': 'How is the WebArena environment configured?', 'reason': 'need details',
    }), json.dumps({'sufficient': True, 'action': 'answer', 'missing_information': '',
                   'rewritten_query': '', 'reason': 'supported'}))
    refiner = EvidenceRefiner(RetrieveStage(searcher), RerankStage(searcher), ReflectStage(reflection))
    trace = TurnTrace(0, 'question')
    result = refiner.run('WebArena 如何复现？', sparse_query='How is WebArena reproduced?', trace=trace)
    assert seen == [('WebArena 如何复现？', 'How is WebArena reproduced?'),
                    ('WebArena 环境如何配置？', 'How is the WebArena environment configured?')]
    assert result.attempts[1].to_dict()['sparse_query'] == seen[1][1]
    assert [call[0] for call in searcher.rerank_calls] == [english for _, english in seen]
    assert [stage.input['sparse_query'] for stage in trace.stages if stage.stage == 'Retrieve'] == [x[1] for x in seen]


def test_translation_evaluation_does_not_send_labels_to_model():
    client = ScriptedClient(json.dumps({'sparse_query_en': 'How is WebArena reproduced?'}))
    assert translate_query('WebArena 如何复现？', client) == 'How is WebArena reproduced?'
    assert 'ground_truth' not in client.calls[0][1]
    result = summarize([
        {'status': 'ok', 'gold': ['c'], 'rankings': {'dense': ['c'], 'hybrid_en': ['x']}},
        {'status': 'failed'},
    ])
    assert result['metrics']['dense']['hit@5'] == .5
    assert result['hybrid_en_losses_vs_dense'] == 1


def test_pipeline_passes_nlu_english_query_without_changing_answer_query():
    from agent import AgentState
    from pipeline.orchestrator import ResearchPipeline
    from tests.support import standard_client

    semantic = 'WebArena 如何复现？'
    english = 'How is WebArena reproduced?'
    seen = []

    class Searcher(FakeSearcher):
        def candidates(self, query, *, mode, filters, sparse_query=None):
            seen.append((query, sparse_query))
            # Use the standard pipeline fixture's identities for citation validation.
            from tests.support import EVIDENCE
            return [EVIDENCE]

    client = standard_client(NLU=json.dumps({
        'intent': 'new_search', 'standalone_query': semantic, 'sparse_query_en': english,
        'resolved_references': [], 'needs_retrieval': True, 'reason': 'new',
        'constraints': [], 'comparison_targets': [],
    }))
    state = AgentState()
    result = ResearchPipeline(client=client, searcher=Searcher()).run(semantic, state)
    assert result.action == 'answer'
    assert seen == [(semantic, english)]
    generate = next(s for s in result.trace.stages if s.stage == 'Generate')
    assert generate.input['nlu']['standalone_query'] == semantic
    assert state.retrieval_state['attempts'][0]['sparse_query'] == english


def test_empty_evidence_retry_preserves_translation_for_same_query():
    seen = []

    class EmptySearcher(FakeSearcher):
        def candidates(self, query, *, mode, filters, sparse_query=None):
            seen.append(sparse_query)
            return []

    searcher = EmptySearcher()
    refiner = EvidenceRefiner(RetrieveStage(searcher), RerankStage(searcher), ReflectStage(None))
    result = refiner.run('WebArena 如何复现？', sparse_query='How is WebArena reproduced?')
    assert result.reflection['action'] == 'refuse'
    assert seen == ['How is WebArena reproduced?'] * 2


def test_mixed_english_prose_can_be_inflected():
    query = "Self-RAG 的 reflection token 如何经过 critic model 训练？"
    translated = "How are Self-RAG reflection tokens trained using critic models?"
    assert english_sparse_query(query, translated) == translated


def test_reflect_retry_accepts_inflected_prose():
    from pipeline.stages import _reflect_schema

    decision = _reflect_schema({
        'action': 'retrieve_again', 'sufficient': False,
        'missing_information': 'training passage', 'reason': 'find the training evidence',
        'rewritten_query': 'Self-RAG 的 reflection token 和 critic model 如何训练？',
        'sparse_query_en': 'How are Self-RAG reflection tokens and critic models trained?',
    })
    assert decision['action'] == 'retrieve_again'
