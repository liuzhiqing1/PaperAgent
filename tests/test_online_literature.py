"""Source preservation, real HTTP parsing and import workflows using synthetic papers."""

import json
from unittest.mock import Mock

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from agent import AgentState
from pipeline.orchestrator import ResearchPipeline
from pipeline.stages import _guardrail_schema
from retrieval.literature import ArxivSearch, arxiv_id
from tests.support import (
    WEB_HEADERS,
    FakeSearcher,
    allow_guard,
    standard_client,
    wait_web_job,
)
from web.app import create_app


def paper(number):
    identifier = f'2611.0000{number}v1'
    pid = 'arxiv-' + identifier[:-2]
    meta = {'paper_id': pid, 'arxiv_id': identifier, 'title': f'Cedar {number}: Retrieval reflection',
            'source': f'https://arxiv.org/abs/{identifier}', 'published': '2026-11-01',
            'origin': 'web', 'authors': ['Synthetic Author'], 'venue': 'arXiv'}
    return {**meta, 'introduction_chunks': [{**meta, 'chunk_id': pid + ':abstract',
            'section': 'Abstract', 'chunk_index': 0, 'text': f'Cedar {number} uses reflection to improve retrieval.'}]}


def model(source='web', count=2, importing=False, selected=(1, 2, 3)):
    return standard_client(
        Guardrails=json.dumps(allow_guard(search_source=source, result_count=count, import_requested=importing)),
        NLU=json.dumps({'intent': 'follow_up', 'request_type': 'paper_discovery',
            # Reproduce the original defect: a bad rewrite may NOT change execution source.
            'standalone_query': '在本地找 Cedar 相关论文', 'needs_retrieval': True,
            'knowledge_mode': 'paper', 'reason': 'related papers', 'excluded_titles': [],
            'web_query': 'all:retrieval AND all:reflection'}),
        Reflect=json.dumps({'matches': [{'paper_id': paper(i)['paper_id'], 'reason': '讨论检索与自我反思。'}
                                       for i in selected], 'reason': 'Related abstracts.'}),
    )


class Literature:
    def __init__(self):
        self.calls, self.downloads = [], []

    def search(self, query, excluded_titles, *, sort_by='relevance'):
        self.calls.append((query, excluded_titles))
        return [paper(i) for i in (1, 2, 3)]

    def download(self, identifier, path):
        self.downloads.append(identifier)
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((40, 40), f'{identifier}: Synthetic full text about retrieval and reflection.')
            pdf.save(path)


@pytest.mark.parametrize('source,importing', [('web', False), ('both', False), ('unspecified', True)])
def test_off_mode_never_searches_local_in_place_of_network(tmp_path, source, importing):
    local, web = Mock(), Literature()
    state = AgentState(messages=[{'role': 'assistant', 'content': '上轮已查找本地论文。'}])
    result = ResearchPipeline({'retrieval': {'corpus_dir': str(tmp_path)}},
        client=model(source, importing=importing), searcher=local, literature=web).run('再从网上找两篇相关文献', state)
    assert result.action == 'unsupported'
    assert '联网模式' in result.answer
    assert not local.mock_calls and not web.calls and not web.downloads
    assert state.semantic_state['request']['search_source'] == source
    assert state.semantic_state['request']['result_count'] == 2
    assert not result.references


@pytest.mark.parametrize('source', ['web', 'unspecified'])
def test_on_mode_uses_network_and_enforces_count_despite_local_rewrite(tmp_path, source):
    local, web = Mock(), Literature()
    state = AgentState()
    result = ResearchPipeline({'online_enabled': True, 'retrieval': {'corpus_dir': str(tmp_path)}},
        client=model(source), searcher=local, literature=web).run('再从网上找两篇相关文献', state)
    assert result.action == 'answer' and len(result.references) == 2
    assert '本次 arXiv 搜索结果' in result.answer
    assert not local.mock_calls and len(web.calls) == 1 and not web.downloads
    assert state.semantic_state['effective_source'] == 'web'


def test_explicit_local_overrides_online_switch_and_reports_shortfall(tmp_path):
    local, web = Mock(), Literature()
    local.catalogue.return_value = [paper(1)]
    result = ResearchPipeline({'online_enabled': True, 'retrieval': {'corpus_dir': str(tmp_path)}},
        client=model('local', selected=(1,)), searcher=local, literature=web).run('不要联网，只在库里找两篇', AgentState())
    assert len(result.references) == 1 and '只找到 1 篇' in result.answer
    assert not web.calls


def test_both_sources_are_used_and_duplicate_titles_are_merged(tmp_path):
    local, web = Mock(), Literature()
    local.catalogue.return_value = [paper(1)]
    result = ResearchPipeline({'online_enabled': True, 'retrieval': {'corpus_dir': str(tmp_path)}},
        client=model('both'), searcher=local, literature=web).run('库里和网上都找', AgentState())
    assert result.action == 'answer' and len(result.references) == 2
    local.catalogue.assert_called_once()
    assert len(web.calls) == 1
    assert len(next(s.output for s in result.trace.stages if s.stage == 'Retrieve')) == 3


@pytest.mark.parametrize('failure', [None, TimeoutError('arXiv timeout')])
def test_online_no_matches_and_network_failure_are_distinct(tmp_path, failure):
    web = Mock()
    web.search.side_effect = failure
    web.search.return_value = []
    result = ResearchPipeline({'online_enabled': True, 'retrieval': {'corpus_dir': str(tmp_path)}},
        client=model(selected=()), searcher=Mock(), literature=web).run('找相关论文', AgentState())
    assert result.action == ('no_match' if failure is None else 'refuse')
    assert result.trace.status == ('ok' if failure is None else 'degraded')
    assert ('本次 arXiv 搜索结果' in result.answer) == (failure is None)


@pytest.mark.parametrize('scope', [{}, {'search_source': 'guess'},
    {'search_source': 'web', 'result_count': True, 'import_requested': False},
    {'search_source': 'web', 'result_count': -2, 'import_requested': False}])
def test_invalid_source_contract_is_not_silently_defaulted(scope):
    with pytest.raises(ValueError):
        _guardrail_schema({'action': 'allow', 'reason': 'papers', 'request': scope})


FEED = '''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2611.00001v2</id><title>Cedar: Retrieval\n reflection</title>
<summary>Uses reflection to improve retrieval.</summary><published>2026-11-01T00:00:00Z</published>
<author><name>Synthetic Author</name></author></entry></feed>'''


def test_arxiv_feed_and_exclusions(monkeypatch):
    monkeypatch.setattr('retrieval.literature.time.sleep', lambda _: None)
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, text=FEED)
    service = ArxivSearch(transport=httpx.MockTransport(transport))
    found = service.search('all:retrieval')
    assert found[0]['title'] == 'Cedar: Retrieval reflection'
    assert found[0]['authors'] == ['Synthetic Author']
    assert found[0]['paper_id'] == 'arxiv-2611.00001'
    assert found[0]['source'] == 'https://arxiv.org/abs/2611.00001v2'
    assert service.search('all:retrieval', ['Cedar']) == []
    assert requests[0].url.params['max_results'] == '30'


@pytest.mark.parametrize('body', ['<html>blocked</html>', '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors</id></entry></feed>'])
def test_arxiv_bad_responses_are_errors_not_empty_results(monkeypatch, body):
    monkeypatch.setattr('retrieval.literature.time.sleep', lambda _: None)
    service = ArxivSearch(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=body)))
    with pytest.raises(ValueError):
        service.search('all:retrieval')


def test_downloader_rejects_non_pdf_and_offsite_redirects(tmp_path, monkeypatch):
    monkeypatch.setattr('retrieval.literature.time.sleep', lambda _: None)
    service = ArxivSearch(transport=httpx.MockTransport(lambda r: httpx.Response(200, text='not a PDF')))
    with pytest.raises(ValueError, match='不是 PDF'):
        service.download('2611.00001', tmp_path / 'paper.pdf')
    visited = []
    def redirect(request):
        visited.append(request.url.host)
        return httpx.Response(302, headers={'Location': 'http://127.0.0.1/private'})
    service = ArxivSearch(transport=httpx.MockTransport(redirect))
    with pytest.raises(ValueError, match='unsupported host'):
        service.download('2611.00001', tmp_path / 'paper.pdf')
    assert visited == ['arxiv.org']
    with pytest.raises(ValueError):
        arxiv_id('https://example.com/file.pdf')


@pytest.mark.parametrize('failure', [None, 'download', 'index'])
def test_web_search_and_import_preserve_originals_and_report_partial_failures(tmp_path, failure):
    cfg = {'model': 'deepseek-flash', 'retrieval': {'corpus_dir': str(tmp_path / 'corpus')}}
    def factory(config):
        return ResearchPipeline(config, client=model(importing=True), searcher=FakeSearcher())
    app = create_app(cfg, tmp_path / 'workspace', pipeline_factory=factory)
    workspace = app.state.workspace
    workspace.literature = Literature()
    if failure == 'download':
        download = workspace.literature.download
        def partial(identifier, path):
            if identifier == paper(2)['arxiv_id']:
                raise OSError('synthetic download failure')
            download(identifier, path)
        workspace.literature.download = partial
    def build():
        if failure == 'index':
            raise ValueError('synthetic index failure')
        with workspace.store.connect() as db:
            db.execute('UPDATE papers SET indexed=1')
        return {'paper_count': len(workspace.library.papers())}
    workspace.index_builder = build
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post('/api/sessions').json()['id']
        job = client.post(f'/api/sessions/{sid}/messages', json={
            'question': '从网上找两篇并下载导入', 'online_enabled': True}).json()
        result = wait_web_job(client, job)
        assert result['status'] == 'completed' and result['online_enabled'] is True
        papers = client.get('/api/papers').json()
        assert len(papers) == (1 if failure == 'download' else 2)
        assert all(p['has_original'] and p['source'].startswith('https://arxiv.org/abs/') for p in papers)
        assert all(p['indexed'] == (failure != 'index') for p in papers)
        assert client.get(f"/api/papers/{papers[0]['id']}/original").content.startswith(b'%PDF')
        answer = result['result']['answer_html']
        expected = {None: '检索索引已更新', 'download': '下载或导入失败', 'index': '索引更新失败'}[failure]
        assert expected in answer
        assert result['result']['trace']['status'] == ('ok' if failure is None else 'degraded')
        if failure is None:
            report = workspace.import_papers([paper(1), paper(2)])
            assert '未重复下载' in report['message']
            assert len(workspace.literature.downloads) == 2
        assert not list(workspace.root.glob('paperagent-download-*'))
