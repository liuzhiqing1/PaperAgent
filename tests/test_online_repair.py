"""Real HTTP contracts and failed-source routing; no paid or live services."""
import json
from unittest.mock import Mock

import httpx
import pytest

from pipeline.discovery import select_papers
from pipeline.orchestrator import ResearchPipeline
from pipeline.state import AgentState
from retrieval.literature import (
    ArxivSearch,
    LiteratureSearchError,
    _html_terms,
    discovery_sort,
)
from tests.support import SequenceClient
from tests.test_online_literature import FEED, Literature, model, paper


def card(identifier='2611.00002', version=1, submitted='3 November, 2026', announced='November 2026'):
    return f'''<li class="arxiv-result">
    <p class="list-title"><a href="https://arxiv.org/abs/{identifier}">arXiv:{identifier}</a></p>
    <p class="title is-5 mathjax">Cedar <span class="search-hit">RAG</span> &amp; Retrieval</p>
    <p class="authors"><span>Authors:</span><a href="/search/?author=one">First Author</a>,
    <a href="/search/?author=two">Second Author</a></p>
    <p class="abstract"><span class="abstract-short">Truncated...</span>
    <span class="abstract-full" id="{identifier}v{version}-abstract-full">Full
    <span class="search-hit">retrieval</span> abstract.<a onclick="toggle()">Less</a></span></p>
    <p class="is-size-7"><span>Submitted</span> {submitted}; <span>originally announced</span> {announced}.</p>
    </li>'''


@pytest.fixture(autouse=True)
def no_network_wait(monkeypatch):
    monkeypatch.setattr('retrieval.literature.time.sleep', lambda _: None)


def test_api_403_uses_official_page_and_preserves_full_abstract_identity_and_sort():
    visited = []

    def transport(request):
        visited.append(request)
        if request.url.host == 'export.arxiv.org':
            return httpx.Response(403)
        return httpx.Response(200, text=card() + card('2611.00001', submitted='1 November, 2026'))

    service = ArxivSearch(transport=httpx.MockTransport(transport))
    results = service.search('all:"retrieval augmented generation" OR all:RAG', sort_by='submittedDate')
    assert len(visited) == 2  # A 403 is not repeatedly requested.
    assert visited[0].url.params['sortBy'] == 'submittedDate'
    assert visited[1].url.host == 'arxiv.org' and visited[1].url.path == '/search/'
    assert visited[1].url.params['order'] == '-announced_date_first'
    assert visited[1].url.params['query'] == '"retrieval augmented generation"'
    assert [r['published'] for r in results] == ['2026-11-03', '2026-11-01']
    first = results[0]
    assert first['title'] == 'Cedar RAG & Retrieval'
    assert first['authors'] == ['First Author', 'Second Author']
    assert first['introduction_chunks'][0]['text'] == 'Full retrieval abstract.'
    assert first['arxiv_id'] == '2611.00002v1'
    assert service.last_search['fallback'] and service.last_search['api_error'] == 'HTTP 403'


def test_old_revised_paper_does_not_get_a_fabricated_new_publication_date():
    service = ArxivSearch(transport=httpx.MockTransport(lambda r: httpx.Response(
        403) if r.url.host == 'export.arxiv.org' else httpx.Response(
            200, text=card('2503.00001', version=2, announced='March 2025'))))
    result = service.search('all:retrieval')[0]
    assert result['published'] == '2025-03'
    assert result['updated'] == '2026-11-03'


@pytest.mark.parametrize('body,valid_empty', [
    ('<p>Sorry, your query for nothing produced no results.</p>', True),
    ('<html><title>Access denied</title></html>', False),
    ('<html>layout changed</html>', False),
])
def test_page_errors_are_not_reported_as_no_matches(body, valid_empty):
    service = ArxivSearch(transport=httpx.MockTransport(lambda r: httpx.Response(
        403) if r.url.host == 'export.arxiv.org' else httpx.Response(200, text=body)))
    if valid_empty:
        assert service.search('all:retrieval') == []
    else:
        with pytest.raises(LiteratureSearchError, match='均未成功'):
            service.search('all:retrieval')


def test_both_sources_failed_gives_actionable_status_and_does_not_loop():
    visited = []
    def transport(request):
        visited.append(request)
        return httpx.Response(403 if request.url.host == 'export.arxiv.org' else 503)
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    with pytest.raises(LiteratureSearchError, match='API：HTTP 403；网页：HTTP 503'):
        service.search('all:retrieval')
    assert len(visited) == 3  # Once for 403, twice for transient 503.


def test_transient_api_error_retries_then_succeeds_without_fallback():
    responses = [httpx.Response(503), httpx.Response(200, text=FEED)]
    visited = []
    def transport(request):
        visited.append(request)
        return responses.pop(0)
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    assert len(service.search('all:retrieval')) == 1
    assert len(visited) == 2 and not service.last_search['fallback']


def test_fallback_cannot_follow_offsite_redirects():
    def transport(request):
        if request.url.host == 'export.arxiv.org':
            return httpx.Response(403)
        return httpx.Response(302, headers={'Location': 'https://example.org/private'})
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    with pytest.raises(LiteratureSearchError):
        service.search('all:retrieval')


def test_exclusions_still_apply_to_page_results():
    service = ArxivSearch(transport=httpx.MockTransport(lambda r: httpx.Response(
        403) if r.url.host == 'export.arxiv.org' else httpx.Response(200, text=card())))
    assert service.search('all:retrieval', ['Cedar RAG & Retrieval']) == []


def test_failed_retrieve_skips_reflect_and_keeps_failure_in_answer():
    web = Mock()
    web.search.side_effect = LiteratureSearchError('arXiv API 与官方网页检索均未成功（HTTP 403）。')
    client = model()
    result = ResearchPipeline({'online_enabled': True}, client=client, searcher=Mock(), literature=web).run(
        '从网上找论文', AgentState())
    assert result.action == 'refuse' and result.trace.status == 'degraded'
    assert 'HTTP 403' in result.answer and not result.references
    assert next(s for s in result.trace.stages if s.stage == 'Reflect').status == 'skipped'
    assert client.values['Reflect']  # No wasted model call after a failed search.
    assert len([s for s in result.trace.stages if s.status == 'error']) == 1


def test_latest_survives_bad_query_rewrite_and_sorts_before_count_limit():
    web = Literature()
    original = web.search
    observed = []
    def search(query, excluded_titles, **kwargs):
        observed.append(kwargs)
        items = original(query, excluded_titles, **kwargs)
        for item, published in zip(items, ['2026-10-01', '2026-12-01', '2026-11-01']):
            item['published'] = published
            for chunk in item['introduction_chunks']:
                chunk['published'] = published
        return items
    web.search = search
    result = ResearchPipeline({'online_enabled': True}, client=model(count=2), searcher=Mock(), literature=web).run(
        '从网上找最新的两篇 RAG 论文', AgentState())
    assert observed == [{'sort_by': 'submittedDate'}]
    assert [r['published'] for r in result.references] == ['2026-12-01', '2026-11-01']


def test_empty_local_and_failed_web_are_failure_but_available_local_is_explicit_partial():
    web, local = Mock(), Mock()
    web.search.side_effect = LiteratureSearchError('网络不可用')
    local.catalogue.return_value = [paper(1)]
    result = ResearchPipeline({'online_enabled': True}, client=model('both', selected=(1,)),
                              searcher=local, literature=web).run('库里和网上都找', AgentState())
    assert result.action == 'answer' and '仅来自本地论文库' in result.answer
    assert len(result.references) == 1


def test_newest_selection_uses_metadata_not_llm_order():
    items = [paper(1), paper(2)]
    items[0]['published'], items[1]['published'] = '2025-01', '2026-12'
    client = SequenceClient(json.dumps({'matches': [{'paper_id': p['paper_id'], 'reason': 'relevant'} for p in items],
                                       'reason': 'relevant'}))
    selected = select_papers(client, 'latest', items, result_count=1, sort_by='submittedDate')
    assert selected['matches'][0]['paper_id'] == items[1]['paper_id']


@pytest.mark.parametrize('question,expected', [('最新 RAG 论文', 'submittedDate'), ('latest papers', 'submittedDate'),
    ('近期论文，按相关性排序', 'relevance'), ('相关论文', 'relevance')])
def test_latest_sort_is_an_explicit_request_parameter(question, expected):
    assert discovery_sort(question) == expected


def test_complex_exclusion_is_not_silently_dropped_by_fallback():
    with pytest.raises(LiteratureSearchError, match='复杂排除'):
        _html_terms('all:retrieval ANDNOT all:medical')
