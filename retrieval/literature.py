"""arXiv literature search and bounded PDF downloads from the same public source."""

import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, date, datetime
from html.parser import HTMLParser

import httpx

ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV = '{http://arxiv.org/schemas/atom}'
_lock = threading.Lock()
_last_request = 0.0
SORTS = {'relevance', 'submittedDate', 'lastUpdatedDate'}
API_URL = 'https://export.arxiv.org/api/query'


class LiteratureSearchError(ValueError):
    """A public, actionable search failure, independent of model completion."""


class ArxivAPIError(LiteratureSearchError):
    """An error Atom entry returned by the API, rather than a paper."""


def discovery_sort(question):
    if re.search(r'相关[性度].*排序|按相关|by relevance', question, re.IGNORECASE):
        return 'relevance'
    return 'submittedDate' if re.search(r'最新|最近|近期|按时间|时间倒序|\blatest\b|\bnewest\b|\brecent\b', question, re.IGNORECASE) else 'relevance'


def _html_terms(query):
    # The public search form does not understand API field prefixes. Use core
    # topic terms for candidate recall; Reflect still checks the original request.
    if re.search(r'\b(?:ANDNOT|NOT)\b|submittedDate:|lastUpdatedDate:', query, re.IGNORECASE):
        raise LiteratureSearchError('arXiv API 不可用，当前复杂排除／日期检索式无法转换为网页检索。请改用主题关键词后重试。')
    phrases = re.findall(r'"([^"]+)"', query)
    if phrases and re.search(r'\bOR\b', query):
        return '"' + phrases[0] + '"'
    plain = re.sub(r'\b[a-zA-Z_]+:', '', query)
    plain = re.sub(r'\b(?:AND|OR)\b|[()]', ' ', plain)
    plain = ' '.join(plain.split())
    if not plain or len(plain) > 1000:
        raise LiteratureSearchError('无法构造有效的网页检索关键词，请缩短搜索主题。')
    return plain


def _paper(identifier, title, abstract, published, authors, venue='arXiv', **extra):
    identifier = arxiv_id(identifier)
    pid = 'arxiv-' + re.sub(r'v\d+$', '', identifier).replace('/', '-')
    meta = {'paper_id': pid, 'title': title, 'arxiv_id': identifier,
            'source': 'https://arxiv.org/abs/' + identifier,
            'source_url': 'https://arxiv.org/abs/' + identifier,
            'pdf_url': 'https://arxiv.org/pdf/' + identifier,
            'published': published, 'authors': authors, 'venue': venue, 'origin': 'web', **extra}
    return {**meta, 'introduction_chunks': [{**meta, 'chunk_id': pid + ':abstract',
            'section': 'Abstract', 'chunk_index': 0, 'text': abstract}]}


class _SearchPage(HTMLParser):
    """Read the official public result cards, including nested highlights."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.frames, self.papers, self.current = [], [], None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set(attrs.get('class', '').split())
        entry = tag == 'li' and 'arxiv-result' in classes
        if entry:
            self.current = {'title': [], 'abstract': [], 'date': [], 'authors': [], 'identifier': '', 'version': ''}
        target = self.frames[-1]['target'] if self.frames else None
        author = False
        if self.current is not None:
            if tag == 'p' and 'title' in classes:
                target = self.current['title']
            elif tag == 'span' and 'abstract-full' in classes:
                target = self.current['abstract']
                self.current['version'] = attrs.get('id', '')
            elif tag == 'p' and classes == {'is-size-7'}:
                target = self.current['date']
            elif tag == 'p' and 'authors' in classes:
                target = None
            elif tag == 'a' and any(f['authors'] for f in self.frames):
                target, author = [], True
            elif tag == 'a' and target is self.current['abstract']:
                target = None  # Skip the "Less" button, preserving surrounding text.
            href = attrs.get('href', '')
            if tag == 'a' and re.match(r'https://arxiv\.org/abs/', href):
                self.current['identifier'] = href
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.frames.append({'tag': tag, 'target': target, 'author': author, 'entry': entry, 'authors': 'authors' in classes})

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if self.current is not None and self.frames and self.frames[-1]['target'] is not None:
            self.frames[-1]['target'].append(data)

    def handle_endtag(self, tag):
        index = next((i for i in range(len(self.frames) - 1, -1, -1) if self.frames[i]['tag'] == tag), None)
        if index is None:
            return
        frame = self.frames[index]
        del self.frames[index:]
        if self.current is not None and frame['author']:
            self.current['authors'].append(' '.join(''.join(frame['target']).split()))
        if self.current is not None and frame['entry']:
            item = self.current
            self.current = None
            title = ' '.join(''.join(item['title']).split())
            abstract = ' '.join(''.join(item['abstract']).split())
            dates = ' '.join(''.join(item['date']).split())
            months = {name: i for i, name in enumerate(('January', 'February', 'March', 'April', 'May', 'June',
                                                       'July', 'August', 'September', 'October', 'November', 'December'), 1)}
            submitted = re.search(r'Submitted\s+(\d{1,2})\s+(\w+),?\s+(\d{4})', dates)
            announced = re.search(r'originally announced\s+(\w+)\s+(\d{4})', dates)
            published, updated = '', ''
            if submitted and submitted[2] in months:
                updated = date(int(submitted[3]), months[submitted[2]], int(submitted[1])).isoformat()
            if announced and announced[1] in months:
                published = f'{announced[2]}-{months[announced[1]]:02}'
            if 'v1-abstract-full' in item['version']:
                published = updated
            if not item['identifier'] or not title or not abstract or not published:
                raise ValueError('arXiv search result is missing identity, title, abstract or date')
            versioned = re.fullmatch(r'(.+v\d+)-abstract-full', item['version'])
            identifier = versioned[1] if versioned else item['identifier']
            if re.sub(r'v\d+$', '', arxiv_id(identifier)) != re.sub(r'v\d+$', '', arxiv_id(item['identifier'])):
                raise ValueError('arXiv search result identity does not match abstract')
            self.papers.append(_paper(identifier, title, abstract, published, item['authors'],
                                      updated=updated, search_backend='arxiv_html'))


def arxiv_id(value):
    """Accept modern and legacy arXiv identifiers, optionally in canonical URLs."""
    value = re.sub(r'^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/', '', value)
    value = re.sub(r'\.pdf$', '', value)
    if not re.fullmatch(r'(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?', value):
        raise ValueError('Invalid arXiv identifier')
    return value


def paper_key(value):
    return re.sub(r'[^\w]', '', value.casefold())


class ArxivSearch:
    def __init__(self, *, transport=None, retries=1, api_method='auto',
                 allow_html_fallback=True, cache_ttl=86400, cache_size=128):
        if api_method not in {'auto', 'GET', 'POST'}:
            raise ValueError('arXiv API method must be auto, GET or POST')
        if cache_ttl < 0 or cache_size < 1:
            raise ValueError('arXiv cache TTL must be non-negative and size positive')
        self.transport = transport
        self.retries = retries
        self.api_method = api_method
        self.allow_html_fallback = allow_html_fallback
        self.cache_ttl, self.cache_size = cache_ttl, cache_size
        self._cache = OrderedDict()
        self._search_lock = threading.RLock()
        self.last_search = {}

    @contextmanager
    def connection(self):
        global _last_request
        # arXiv requires a single connection and at least three seconds between calls.
        with _lock:
            time.sleep(max(0, 3 - (time.monotonic() - _last_request)))

            def check_host(request):
                if request.url.scheme != 'https' or request.url.host not in {'arxiv.org', 'export.arxiv.org'}:
                    raise ValueError('arXiv request redirected to an unsupported host')

            try:
                with httpx.Client(timeout=httpx.Timeout(20, connect=10), follow_redirects=True, transport=self.transport,
                                  headers={'User-Agent': 'PaperAgent/1.0 (local research library)'},
                                  event_hooks={'request': [check_host]}) as client:
                    yield client
            finally:
                _last_request = time.monotonic()

    def _request(self, url, params, *, method='GET'):
        for attempt in range(self.retries + 1):
            response = None
            try:
                with self.connection() as client:
                    kwargs = {'params': params} if method == 'GET' else {'data': params}
                    response = client.request(method, url, **kwargs, headers={
                        'Accept': 'application/atom+xml' if url == API_URL else 'text/html',
                    })
                    response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in {408, 429, 500, 502, 503, 504} or attempt == self.retries:
                    raise
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            # Respect Retry-After for transient failures, with a bounded wait.
            delay = response.headers.get('retry-after', '3') if response is not None else '3'
            time.sleep(min(10, max(3, float(delay))) if delay.isdigit() else 3)

    def search(self, query, excluded_titles=(), *, sort_by='relevance'):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Online search requires an arXiv query')
        if sort_by not in SORTS:
            raise ValueError('Unsupported arXiv sort order')
        query = query.strip()
        # Keep the original candidate pool: exclusions are specific to each turn.
        # A per-client lock also coalesces concurrent identical searches.
        key = (query, sort_by, self.api_method, self.allow_html_fallback)
        with self._search_lock:
            cached = self._cache.get(key)
            if cached and 0 <= time.monotonic() - cached[0] < self.cache_ttl:
                self._cache.move_to_end(key)
                papers, self.last_search = deepcopy(cached[1:])
                self.last_search['cache_hit'] = True
            else:
                self._cache.pop(key, None)
                papers = self._search(query, sort_by)
                self.last_search.update(cache_hit=False, cache_ttl_seconds=self.cache_ttl,
                                        searched_at=datetime.now(UTC).isoformat())
                if self.cache_ttl:
                    self._cache[key] = (time.monotonic(), deepcopy(papers), deepcopy(self.last_search))
                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        excluded = {paper_key(t) for t in excluded_titles}
        papers = {p['paper_id']: p for p in papers if not excluded.intersection(
            paper_key(t) for t in (p['paper_id'], p['title'], p['title'].split(':', 1)[0]))}
        found = list(papers.values())
        if sort_by != 'relevance':
            field = 'updated' if sort_by == 'lastUpdatedDate' else 'published'
            found.sort(key=lambda p: p.get(field) or p['published'], reverse=True)
        return found[:30]

    def _search(self, query, sort_by):
        params = {'search_query': query, 'start': 0, 'max_results': 30,
                  'sortBy': sort_by, 'sortOrder': 'descending'}
        method = self.api_method
        if method == 'auto':
            method = 'POST' if len(str(httpx.URL(API_URL, params=params))) > 2000 else 'GET'
        self.last_search = {'backend': 'arxiv_api', 'sort_by': sort_by, 'fallback': False,
                            'endpoint': API_URL, 'api_method': method}
        try:
            response = self._request(API_URL, params, method=method)
            papers = self._feed(response.content)
        except ArxivAPIError as exc:
            self.last_search['api_error'] = str(exc)
            raise  # A rejected query should be corrected, not broadened on HTML.
        except (httpx.HTTPError, ValueError, ET.ParseError) as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            self.last_search['api_error'] = f'HTTP {code}' if code else type(exc).__name__
            if code in {400, 401, 422}:
                raise LiteratureSearchError(f'arXiv API 拒绝了检索式（HTTP {code}），请调整关键词后重试。') from exc
            if not self.allow_html_fallback:
                raise LiteratureSearchError(
                    f'arXiv API 请求失败（{self.last_search["api_error"]}）；当前为仅 API 模式，未使用网页备用检索。'
                    '请检查网络或稍后重试。') from exc
            plain = _html_terms(query)
            self.last_search.update(backend='arxiv_html', fallback=True,
                query=plain, scope_note='官方网页按核心主题词召回，原始条件由论文筛选阶段继续核对。')
            try:
                response = self._request('https://arxiv.org/search/', {
                    'query': plain, 'searchtype': 'all', 'abstracts': 'show', 'size': 50,
                    'order': {'relevance': '', 'submittedDate': '-announced_date_first',
                              'lastUpdatedDate': '-submitted_date'}[sort_by],
                })
                parser = _SearchPage()
                parser.feed(response.text)
                parser.close()
                papers = parser.papers
                if not papers and not re.search(r'Sorry, your query[\s\S]*?produced no results', response.text):
                    raise ValueError('arXiv public search page did not contain results or a no-result notice')
            except (httpx.HTTPError, ValueError) as fallback:
                status = fallback.response.status_code if isinstance(fallback, httpx.HTTPStatusError) else None
                reason = f'HTTP {status}' if status else '连接超时或返回格式异常'
                raise LiteratureSearchError(
                    f'arXiv API 与官方网页检索均未成功（API：{self.last_search["api_error"]}；网页：{reason}）。'
                    '本次未取得有效搜索结果，请检查网络后重新提交，或稍后重试。') from fallback
        return papers

    @staticmethod
    def _feed(content):
        root = ET.fromstring(content)
        if root.tag != ATOM + 'feed':
            raise ValueError('arXiv did not return a search feed')
        papers = {}
        for entry in root.findall(ATOM + 'entry'):
            entry_id = entry.findtext(ATOM + 'id', '')
            if re.match(r'https?://(?:export\.)?arxiv\.org/api/errors(?:[#/?]|$)', entry_id):
                message = ' '.join(entry.findtext(ATOM + 'summary', 'Unknown arXiv API error').split())[:500]
                raise ArxivAPIError(f'arXiv API 返回错误：{message}。请检查检索式或论文标识。')
            identifier = arxiv_id(entry_id)
            pid = 'arxiv-' + re.sub(r'v\d+$', '', identifier).replace('/', '-')
            title = ' '.join(entry.findtext(ATOM + 'title', '').split())
            abstract = ' '.join(entry.findtext(ATOM + 'summary', '').split())
            if not title or not abstract:
                raise ValueError('arXiv returned a paper without title or abstract')
            metadata = {'paper_id': pid, 'title': title, 'arxiv_id': identifier,
                        'source': 'https://arxiv.org/abs/' + identifier,
                        'source_url': 'https://arxiv.org/abs/' + identifier,
                        'pdf_url': 'https://arxiv.org/pdf/' + identifier,
                        'published': entry.findtext(ATOM + 'published', '')[:10],
                        'authors': [a.findtext(ATOM + 'name', '') for a in entry.findall(ATOM + 'author')],
                        'venue': entry.findtext(ARXIV + 'journal_ref', '') or 'arXiv',
                        'origin': 'web', 'updated': entry.findtext(ATOM + 'updated', '')[:10],
                        'search_backend': 'arxiv_api'}
            chunk = {**metadata, 'chunk_id': pid + ':abstract', 'section': 'Abstract',
                     'chunk_index': 0, 'text': abstract}
            papers[pid] = {**metadata, 'introduction_chunks': [chunk]}
        return list(papers.values())

    def download(self, identifier, destination):
        url = 'https://arxiv.org/pdf/' + arxiv_id(identifier)
        size = 0
        with self.connection() as client, client.stream('GET', url) as response:
            response.raise_for_status()
            with destination.open('wb') as output:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 50 * 1024 * 1024:
                        raise ValueError('PDF 超过 50 MB，未导入。')
                    output.write(chunk)
        with destination.open('rb') as downloaded:
            if downloaded.read(4) != b'%PDF':
                raise ValueError('下载结果不是 PDF，未导入。')
