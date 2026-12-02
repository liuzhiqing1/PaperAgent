"""Catalogue searches must cover other papers even when one paper dominates chunks."""
import json

import pytest

from agent import AgentState
from pipeline.orchestrator import ResearchPipeline
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from tests.support import standard_client


def searcher(tmp_path):
    value = HybridSearcher(RetrievalConfig(corpus_dir=tmp_path))
    value._chunks = {
        f'{paper}-{i}': {'paper_id': paper, 'chunk_id': f'{paper}-{i}', 'chunk_index': i,
                        'title': title, 'section': 'Abstract', 'text': text}
        for paper, title, text, count in (
            ('selfrag', 'Self-RAG: Reflection', 'Self-reflective retrieval.', 50),
            ('cedar', 'Cedar-RAG: Related Retrieval', 'Uses retrieval to answer research questions.', 2),
            ('orchid', 'Orchid: Image classification', 'Classifies flower photographs.', 1),
        ) for i in range(count)
    }
    return value


def client(matches):
    return standard_client(NLU=json.dumps({
        'intent': 'new_search', 'request_type': 'paper_discovery',
        'standalone_query': '除了 Self-RAG，库中还有哪些相关文章？',
        'sparse_query_en': 'What other related papers are in the library besides Self-RAG?',
        'excluded_titles': ['Self-RAG'], 'needs_retrieval': True, 'knowledge_mode': 'paper',
        'reason': 'find other papers',
    }), Reflect=json.dumps({'matches': matches, 'reason': '检查论文目录中的主题关系。'}))


def test_discovery_excludes_paper_before_model_selection_and_returns_real_titles(tmp_path):
    model = client([{'paper_id': 'cedar', 'reason': '同样研究检索问答。'}])
    result = ResearchPipeline(client=model, searcher=searcher(tmp_path)).run(
        '除了 Self-RAG，库中还有哪些相关文章？', AgentState())
    assert result.action == 'answer'
    assert result.trace.status == 'ok'
    assert [r['paper_id'] for r in result.references] == ['cedar']
    assert 'Cedar-RAG' in result.answer
    catalogue = result.trace.stages[2].output
    assert {p['paper_id'] for p in catalogue} == {'cedar', 'orchid'}
    assert len(catalogue) == 2  # 50 excluded chunks cannot crowd out other papers.
    assert model.values['Generate'] and model.values['Grounding']


def test_no_matching_catalogue_is_a_search_result_not_a_refusal(tmp_path):
    result = ResearchPipeline(client=client([]), searcher=searcher(tmp_path)).run(
        '除了 Self-RAG，库中还有哪些相关文章？', AgentState())
    assert result.action == 'no_match'
    assert result.trace.status == 'ok'
    assert '没有找到符合这次条件的文章' in result.answer
    assert '证据不足' not in result.answer
    assert result.references == []


def test_catalogue_failure_is_not_reported_as_no_matches(tmp_path):
    value = searcher(tmp_path)
    def fail(_):
        raise OSError('index unavailable')
    value.catalogue = fail
    result = ResearchPipeline(client=client([]), searcher=value).run(
        '除了 Self-RAG，库中还有哪些相关文章？', AgentState())
    assert result.action == 'refuse'
    assert result.trace.status == 'degraded'
    assert '没有找到符合' not in result.answer


@pytest.mark.parametrize('identity', ['selfrag', 'Self RAG', 'Self-RAG: Reflection'])
def test_catalogue_resolves_exact_id_title_and_method_name(tmp_path, identity):
    assert {p['paper_id'] for p in searcher(tmp_path).catalogue([identity])} == {'cedar', 'orchid'}


def test_excluded_paper_cannot_be_reintroduced_by_model(tmp_path):
    model = client([{'paper_id': 'selfrag', 'reason': 'wrongly selected'}])
    model.values['Reflect'] *= 2
    result = ResearchPipeline(client=model, searcher=searcher(tmp_path)).run(
        '除了 Self-RAG，库中还有哪些相关文章？', AgentState())
    assert result.trace.status == 'degraded'
    assert result.action != 'no_match'
    assert result.references == []


def test_catalogue_route_does_not_depend_on_vector_retrieval_flags():
    from pipeline.stages import _nlu_schema
    value = _nlu_schema({'intent': 'new_search', 'request_type': 'paper_discovery',
                         'standalone_query': '库中还有哪些相关文章？',
                         'needs_retrieval': False, 'knowledge_mode': 'general', 'reason': 'list catalogue'})
    assert value['needs_retrieval'] is True
    assert value['knowledge_mode'] == 'paper'
    assert value['sparse_query_en'] == ''
