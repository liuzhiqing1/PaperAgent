"""Official GET/POST, Atom errors and daily cache contracts, without the network."""

from urllib.parse import parse_qs

import httpx
import pytest

from retrieval.literature import (
    API_URL,
    ArxivAPIError,
    ArxivSearch,
    LiteratureSearchError,
)
from tests.test_online_literature import FEED
from tests.test_online_repair import card


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr('retrieval.literature.time.sleep', lambda _: None)


@pytest.mark.parametrize('method', ['GET', 'POST'])
def test_official_api_contract_with_boolean_query_and_date_sort(method):
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=FEED, headers={'Content-Type': 'application/atom+xml'})
    service = ArxivSearch(transport=httpx.MockTransport(transport), api_method=method, allow_html_fallback=False)
    query = '(ti:"retrieval augmented generation" OR all:RAG) AND cat:cs.CL'
    results = service.search(query, sort_by='submittedDate')
    assert len(results) == 1 and results[0]['search_backend'] == 'arxiv_api'
    request = requests[0]
    assert request.url.copy_with(query=None) == httpx.URL(API_URL)
    assert request.method == method and request.headers['Accept'] == 'application/atom+xml'
    params = dict(request.url.params) if method == 'GET' else {
        k: v[0] for k, v in parse_qs(request.content.decode()).items()}
    assert params == {'search_query': query, 'start': '0', 'max_results': '30',
                      'sortBy': 'submittedDate', 'sortOrder': 'descending'}
    assert service.last_search['api_method'] == method
    assert service.last_search['fallback'] is False


def test_long_queries_use_documented_post_without_changing_query_semantics():
    query = ' OR '.join(f'ti:"retrieval topic {i}"' for i in range(150))
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=FEED)
    service = ArxivSearch(transport=httpx.MockTransport(transport), allow_html_fallback=False)
    service.search(query)
    assert requests[0].method == 'POST'
    assert parse_qs(requests[0].content.decode())['search_query'] == [query]


def test_api_only_mode_cannot_report_page_success_as_api_success():
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(403)
    service = ArxivSearch(transport=httpx.MockTransport(transport), allow_html_fallback=False)
    with pytest.raises(LiteratureSearchError, match='仅 API 模式'):
        service.search('all:retrieval')
    assert len(requests) == 1 and requests[0].url.host == 'export.arxiv.org'
    assert service.last_search['backend'] == 'arxiv_api'
    assert service.last_search['api_error'] == 'HTTP 403'
    assert service.last_search['fallback'] is False


def test_atom_error_preserves_helpful_message_without_broadening_query():
    requests = []
    body = '''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format</id><title>Error</title>
    <summary>incorrect id format for 1234.12345</summary></entry></feed>'''
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=body)
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    with pytest.raises(ArxivAPIError, match='incorrect id format'):
        service.search('all:retrieval')
    assert len(requests) == 1 and not service.last_search['fallback']


def test_daily_cache_preserves_pool_per_turn_exclusions_and_prevents_mutation():
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=FEED)
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    first = service.search('all:retrieval')
    assert service.last_search['cache_hit'] is False
    first[0]['title'] = 'Changed by caller'
    first[0]['introduction_chunks'][0]['text'] = 'Changed by caller'
    service.last_search['backend'] = 'wrong'
    assert service.search('all:retrieval', ['Cedar']) == []
    assert service.last_search['cache_hit'] is True
    assert service.last_search['backend'] == 'arxiv_api'
    found = service.search('all:retrieval')
    assert found[0]['title'] == 'Cedar: Retrieval reflection'
    assert found[0]['introduction_chunks'][0]['text'] != 'Changed by caller'
    assert len(requests) == 1 and service.last_search['cache_ttl_seconds'] == 86400


def test_cache_expiry_and_sort_are_separate_requests(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr('retrieval.literature.time.monotonic', lambda: clock[0])
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=FEED)
    service = ArxivSearch(transport=httpx.MockTransport(transport), cache_ttl=10)
    service.search('all:retrieval')
    service.search('all:retrieval', sort_by='submittedDate')
    clock[0] += 11
    service.search('all:retrieval')
    assert len(requests) == 3 and service.last_search['cache_hit'] is False


def test_bounded_cache_evicts_least_recent_query():
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=FEED)
    service = ArxivSearch(transport=httpx.MockTransport(transport), cache_size=2)
    for query in ('all:one', 'all:two', 'all:one', 'all:three', 'all:two'):
        service.search(query)
    assert len(requests) == 4


def test_failures_are_not_cached_and_api_recovery_works():
    responses = [httpx.Response(403), httpx.Response(200, text=FEED)]
    service = ArxivSearch(transport=httpx.MockTransport(lambda r: responses.pop(0)), allow_html_fallback=False)
    with pytest.raises(LiteratureSearchError):
        service.search('all:retrieval')
    assert len(service.search('all:retrieval')) == 1
    assert service.last_search['cache_hit'] is False


def test_cached_page_results_keep_source_provenance_and_mode_isolation():
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(403) if request.url.host == 'export.arxiv.org' else httpx.Response(200, text=card())
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    service.search('all:retrieval')
    service.search('all:retrieval')
    assert len(requests) == 2 and service.last_search['cache_hit'] is True
    assert service.last_search['backend'] == 'arxiv_html' and service.last_search['fallback'] is True
    service.allow_html_fallback = False
    with pytest.raises(LiteratureSearchError, match='仅 API 模式'):
        service.search('all:retrieval')
    assert len(requests) == 3
