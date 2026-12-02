const $ = (id) => document.getElementById(id);
let sessionId = localStorage.getItem('paperagent-session');
let papers = [];
let turns = [];
let activeView = 'chat';
let chatSignature = '';
let librarySignature = '';
let submitting = false;
let readerPaper = null;
let selectedPassage = '';
let readerRequest = 0;
let changingSession = true;
let conversationRequest = 0;
const liveStreams = new Map();
const liveSnapshots = new Map();
const welcome = $('conversation').innerHTML;
const pending = (job) => ['queued', 'running'].includes(job.status);
const statusNames = {ok: '完成', skipped: '跳过', degraded: '未完成', error: '失败'};
const tokenNumber = (value) => value == null ? '未返回' : value.toLocaleString('zh-CN');
const stageNames = {Guardrails: '理解问题范围', NLU: '整理问题', Reflect: '检查依据',
  Generate: '生成回答', Grounding: '核对论断', Memory: '压缩记忆'};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function notify(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}
async function api(path, options = {}) {
  const headers = {'X-PaperAgent': 'workspace', ...options.headers};
  if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
  const response = await fetch(path, {...options, headers});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === 'string' ? data.detail : `请求失败（${response.status}）`);
  }
  return response.json();
}
function action(fn) {
  return async (...args) => {
    try { return await fn(...args); }
    catch (error) { notify(error.message); }
  };
}
function setView(view) {
  activeView = view;
  $('chat-view').hidden = view !== 'chat';
  $('library-view').hidden = view !== 'library';
  $('show-chat').classList.toggle('active', view === 'chat');
  $('show-library').classList.toggle('active', view === 'library');
  $('page-title').textContent = view === 'chat' ? '问答空间' : '论文库';
  $('delete-session').hidden = view !== 'chat' || !sessionId;
}
async function loadStatus() {
  const value = await api('/api/status');
  $('model-label').textContent = value.model;
  const states = {ready: '检索已就绪', missing: '尚未建立索引', incomplete: '索引不完整', stale: '索引需要更新', error: '索引检查失败'};
  $('corpus-status').textContent = states[value.corpus_status] || value.corpus_status;
  if (!value.api_key_ready) notify('尚未配置 API 密钥。请在项目 .env 中填写密钥并重启服务。你仍可查看和导入论文。');
}
async function loadSessions() {
  const sessions = await api('/api/sessions');
  $('session-list').replaceChildren(...sessions.map((s) => {
    const item = el('li');
    const button = el('button', s.id === sessionId ? 'selected' : '', s.title);
    button.title = s.title;
    button.onclick = action(() => selectSession(s.id));
    item.append(button);
    return item;
  }));
  return sessions;
}
async function selectSession(id) {
  closeStreams();
  changingSession = true;
  updateComposer();
  sessionId = id;
  localStorage.setItem('paperagent-session', id);
  chatSignature = '';
  turns = [];
  renderSessionMetrics(null);
  $('question').value = '';
  setView('chat');
  try { await Promise.all([loadConversation(), loadSessions()]); }
  finally { changingSession = false; updateComposer(); }
}
async function newSession() {
  changingSession = true;
  updateComposer();
  try {
    const session = await api('/api/sessions', {method: 'POST'});
    await selectSession(session.id);
    $('question').focus();
  } finally { changingSession = false; updateComposer(); }
}
function updateComposer() {
  const busy = changingSession || submitting || turns.some(pending);
  $('send').disabled = busy;
  $('question').disabled = busy;
  $('online-enabled').disabled = busy;
  $('composer-hint').textContent = changingSession ? '正在打开会话…' : busy ? '正在处理本轮问题，完成后可继续追问。' : 'Enter 发送 · Shift + Enter 换行';
}
function metric(label, value) {
  const item = el('div', 'metric');
  item.append(el('span', '', label), el('strong', '', value));
  return item;
}
function renderSessionMetrics(metrics) {
  $('session-metrics').hidden = !metrics;
  if (!metrics) return;
  const {usage, context} = metrics;
  $('session-metrics-summary').textContent = `会话已记录 ${tokenNumber(usage.total_tokens)} Token · 续问上下文约 ${tokenNumber(context.estimated_tokens)} Token`;
  const grid = el('div', 'metrics-grid');
  grid.append(metric('累计输入 Token', tokenNumber(usage.input_tokens)),
    metric('累计输出 Token', tokenNumber(usage.output_tokens)),
    metric('已记录模型调用', `${tokenNumber(usage.call_count)} 次`));
  const memory = context.memory_mode === 'off' ? '会话记忆已关闭'
    : `会话记忆约 ${tokenNumber(context.memory_tokens)} Token${context.memory_budget ? `，压缩阈值 ${tokenNumber(context.memory_budget)} Token` : ''}`;
  const content = $('session-metrics-content');
  content.replaceChildren(grid,
    el('p', 'metrics-note', `续问上下文：最近 ${context.recent_messages} 条消息约 ${tokenNumber(context.history_tokens)} Token；${memory}。`),
    el('p', 'metrics-note', '上下文按文字长度估算，不含下一轮的新问题、阶段提示词和待检索的论文片段。统计在每轮结束后更新。'));
  if (usage.unreported_calls) content.append(el('p', 'metrics-note', `${usage.unreported_calls} 次调用未返回用量，累计 Token 仅包含已返回的数据。`));
  if (usage.untracked_turns) content.append(el('p', 'metrics-note', `${usage.untracked_turns} 轮历史记录没有调用明细，累计值保留已有记录。`));
}
function renderUsage(usage) {
  if (!usage) return el('p', 'metrics-note', '本轮未保存 API 用量明细。');
  const panel = el('details', 'usage');
  const label = usage.reported_calls < usage.call_count ? '已记录' : '本轮';
  const summary = usage.call_count ? `${label}输入 ${tokenNumber(usage.input_tokens)} · 输出 ${tokenNumber(usage.output_tokens)} Token · 模型调用 ${usage.call_count} 次`
    : '本轮未调用模型 · 0 Token';
  panel.append(el('summary', '', summary));
  const grid = el('div', 'metrics-grid');
  grid.append(metric('本轮已记录总用量', `${tokenNumber(usage.total_tokens)} Token`),
    metric('单次最长输入', `${usage.peak_input_estimated ? '约 ' : ''}${tokenNumber(usage.peak_input_tokens)} Token`));
  panel.append(grid, el('p', 'metrics-note', '用量包含各阶段及修复请求。单次最长输入包含该次调用的提示词、对话和依据。'));
  if (usage.peak_input_estimated) panel.append(el('p', 'metrics-note', `${usage.call_count - usage.reported_calls} 次调用未返回用量；这些请求的输入长度按文字估算，不计入 API Token 合计。`));
  if (usage.calls.length) {
    const scroll = el('div', 'usage-table-wrap');
    const table = el('table', 'usage-table');
    const head = el('thead');
    const headings = el('tr');
    for (const title of ['调用', '输入 Token', '输出 Token']) headings.append(el('th', '', title));
    head.append(headings);
    const body = el('tbody');
    usage.calls.forEach((call, index) => {
      const row = el('tr');
      row.append(el('td', '', `${index + 1}. ${stageNames[call.stage] || call.stage}${call.status === 'error' ? '（失败）' : ''}`),
        el('td', '', tokenNumber(call.input_tokens)), el('td', '', tokenNumber(call.output_tokens)));
      row.title = call.model;
      body.append(row);
    });
    table.append(head, body);
    scroll.append(table);
    panel.append(scroll);
  }
  return panel;
}
function renderTrace(trace) {
  const panel = el('details', 'trace');
  panel.append(el('summary', '', `查看回答过程 · ${(trace.duration_ms / 1000).toFixed(1)} 秒${trace.status !== 'ok' ? ' · 部分步骤未完成' : ''}`));
  const stages = el('ol', 'stages');
  for (const stage of trace.stages) {
    const row = el('li');
    const heading = el('div', 'stage-head');
    heading.append(el('strong', '', stage.name + (stage.attempt > 1 ? ` · 第 ${stage.attempt} 次` : '')),
      el('span', '', `${statusNames[stage.status] || stage.status} · ${(stage.duration_ms / 1000).toFixed(1)}s`));
    row.append(heading, el('p', stage.status === 'error' ? 'error' : '', stage.summary));
    if (stage.details.length) {
      const details = el('dl');
      for (const field of stage.details) details.append(el('dt', '', field.label), el('dd', '', field.value));
      row.append(details);
    }
    stages.append(row);
  }
  panel.append(stages);
  return panel;
}
function renderTurn(turn) {
  const article = el('article', 'turn');
  article.dataset.jobId = turn.id;
  article.append(el('div', 'question', turn.question), el('div', 'answer-label', 'PAPERAGENT'));
  if (turn.online_enabled) article.append(el('small', 'turn-mode', '联网模式 · arXiv'));
  if (pending(turn)) {
    article.setAttribute('aria-busy', 'true');
    const acknowledgement = el('p', 'live-acknowledgement');
    acknowledgement.hidden = true;
    const progress = el('details', 'live-progress');
    progress.open = turn.online_enabled;
    const current = el('summary', 'live-current', turn.status === 'queued' ? '已排队，等待开始处理' : '正在处理问题');
    current.setAttribute('role', 'status');
    progress.append(current, el('ol', 'live-steps'));
    const answer = el('div', 'answer live-answer');
    answer.hidden = true;
    // Announce step changes rather than re-reading the entire answer for every token.
    answer.setAttribute('aria-live', 'off');
    article.append(acknowledgement, progress, answer);
  } else if (turn.status === 'error') {
    article.append(el('p', 'error', turn.error));
    if (turn.can_resume) {
      const resume = el('button', 'secondary', '继续上次问答');
      resume.onclick = action(async () => {
        await api(`/api/jobs/${turn.id}/resume`, {method: 'POST'});
        chatSignature = '';
        await loadConversation();
      });
      article.append(resume);
    }
  } else {
    const result = turn.result;
    const answer = el('div', 'answer');
    answer.innerHTML = result.answer_html;
    answer.onclick = action(async (event) => {
      const citation = event.target.closest('[data-reference]');
      if (citation) {
        const ref = result.references.find((r) => String(r.number) === citation.dataset.reference);
        if (ref) await openReference(ref, citation.closest('p,li')?.textContent || '');
      }
    });
    article.append(answer);
    if (result.references.length) {
      const references = el('div', 'references');
      references.append(el('h3', '', '参考文献'));
      for (const ref of result.references) {
        const button = el('button', 'reference', `[${ref.number}] ${ref.title}`);
        button.append(el('small', '', [ref.venue, ref.published, ref.has_original ? '查看原文 ↗' : '查看来源 ↗'].filter(Boolean).join(' · ')));
        button.onclick = action(() => openReference(ref));
        references.append(button);
      }
      article.append(references);
    }
    article.append(renderUsage(result.usage), renderTrace(result.trace));
  }
  return article;
}

function closeStreams() {
  for (const source of liveStreams.values()) source.close();
  liveStreams.clear();
  liveSnapshots.clear();
}
function showLiveSnapshot(id, value) {
  const article = $('conversation').querySelector(`[data-job-id="${id}"]`);
  const answer = article?.querySelector('.live-answer');
  if (!answer) return;
  const conversation = $('conversation');
  const atBottom = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 100;
  const acknowledgement = article.querySelector('.live-acknowledgement');
  acknowledgement.textContent = value.acknowledgement;
  acknowledgement.hidden = !value.acknowledgement;
  const current = value.progress.at(-1);
  if (current) article.querySelector('.live-current').textContent = current.message;
  const steps = article.querySelector('.live-steps');
  if (steps.children.length !== value.progress.length) {
    steps.replaceChildren(...value.progress.map((step) => {
      const item = el('li');
      item.append(el('span', '', step.message), el('small', '', `${(step.elapsed_ms / 1000).toFixed(1)}s`));
      return item;
    }));
  }
  if (answer.innerHTML !== value.answer_html) answer.innerHTML = value.answer_html;
  answer.hidden = !value.answer_html;
  if (atBottom) conversation.scrollTop = conversation.scrollHeight;
}
function syncStreams() {
  const jobs = turns.filter(pending);
  const ids = new Set(jobs.map(t => t.id));
  $('conversation').classList.toggle('is-streaming', jobs.length > 0);
  for (const [id, source] of liveStreams) {
    if (!ids.has(id)) { source.close(); liveStreams.delete(id); liveSnapshots.delete(id); }
  }
  for (const job of jobs) {
    if (liveSnapshots.has(job.id)) showLiveSnapshot(job.id, liveSnapshots.get(job.id));
    if (liveStreams.has(job.id)) continue;
    const selected = sessionId;
    const source = new EventSource(`/api/jobs/${job.id}/events`);
    liveStreams.set(job.id, source);
    const active = () => selected === sessionId && liveStreams.get(job.id) === source;
    source.addEventListener('snapshot', (event) => {
      if (!active()) return;
      const value = JSON.parse(event.data);
      liveSnapshots.set(job.id, value);
      showLiveSnapshot(job.id, value);
    });
    source.addEventListener('complete', action(async () => {
      if (!active()) return;
      source.close();
      liveStreams.delete(job.id);
      liveSnapshots.delete(job.id);
      await loadConversation();
      await Promise.all([loadSessions(), loadPapers(), loadStatus()]);
    }));
    source.onopen = () => {
      if (active() && liveSnapshots.has(job.id)) showLiveSnapshot(job.id, liveSnapshots.get(job.id));
    };
    source.onerror = () => {
      if (!active()) return;
      const current = $('conversation').querySelector(`[data-job-id="${job.id}"] .live-current`);
      if (current) current.textContent = '进度连接中断，正在重新连接…';
    };
  }
}
async function loadConversation() {
  if (!sessionId) return;
  const selected = sessionId;
  const request = ++conversationRequest;
  const data = await api(`/api/sessions/${selected}`);
  if (selected !== sessionId || request !== conversationRequest) return;
  turns = data.turns;
  renderSessionMetrics(data.metrics);
  const signature = JSON.stringify(turns.map(t => [t.id, t.status]));
  if (signature !== chatSignature) {
    const atBottom = $('conversation').scrollHeight - $('conversation').scrollTop - $('conversation').clientHeight < 100;
    chatSignature = signature;
    if (!turns.length) $('conversation').innerHTML = welcome;
    else $('conversation').replaceChildren(...turns.map(renderTurn));
    if (atBottom) $('conversation').scrollTop = $('conversation').scrollHeight;
  }
  syncStreams();
  updateComposer();
}
async function sendQuestion(event) {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!question || changingSession || submitting || turns.some(pending)) return;
  notify();
  submitting = true;
  updateComposer();
  try {
    if (!sessionId) await newSession();
    await api(`/api/sessions/${sessionId}/messages`, {method: 'POST', body: JSON.stringify({question, online_enabled: $('online-enabled').checked})});
    $('question').value = '';
    await loadConversation();
    $('conversation').scrollTop = $('conversation').scrollHeight;
  } finally {
    submitting = false;
    updateComposer();
  }
}
async function loadPapers() {
  papers = await api('/api/papers');
  $('paper-count').textContent = papers.length;
  renderPapers();
}
function renderPapers() {
  const search = $('paper-search').value.trim().toLocaleLowerCase();
  const filtered = papers.filter(p => p.title.toLocaleLowerCase().includes(search));
  $('library-heading').textContent = `全部文档 · ${papers.length}`;
  $('paper-list').replaceChildren(...filtered.map((paper) => {
    const card = el('li', 'paper-card');
    const meta = el('div', 'paper-meta');
    meta.append(el('span', '', paper.format.toUpperCase() || '原文未下载'), el('span', '', paper.indexed ? '已加入检索' : '待更新索引'));
    const open = el('button', 'secondary', paper.has_original ? '阅读原文 ↗' : '查看来源 ↗');
    open.onclick = action(() => openPaper(paper));
    card.append(meta, el('h3', '', paper.title), el('p', '', [paper.venue, paper.published].filter(Boolean).join(' · ') || '本地文档'), open);
    return card;
  }));
  if (!filtered.length) $('paper-list').append(el('li', 'empty', search ? '没有匹配的论文。' : '论文库还是空的。导入第一份文档，或按 README 下载示例论文后使用新的数据目录启动。'));
}
async function openReference(ref, paragraph = '') {
  const paper = papers.find(p => p.id === ref.paper_id);
  await openPaper(paper || {id: ref.paper_id, title: ref.title, source: ref.source, has_original: ref.has_original}, ref.pages || [], ref.locations || [], paragraph);
}
function externalLink(href, text) {
  const link = el('a', '', text);
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}
async function openPaper(paper, pages = [], locations = [], paragraph = '') {
  const request = ++readerRequest;
  readerPaper = paper;
  selectedPassage = '';
  $('ask-selection').disabled = true;
  $('reader-title').textContent = paper.title;
  $('reader-content').replaceChildren();
  $('reader-footer').replaceChildren();
  $('reader').hidden = false;
  document.body.classList.add('reading');
  $('reader-hint').textContent = locations.length ? '已高亮引用依据，点击页码定位。' : '全文阅读；选中文字可提问。';
  if (paper.source) $('reader-footer').append(externalLink(paper.source, '论文来源 ↗'));
  if (!paper.has_original) {
    $('reader-content').append(el('p', '', '当前没有保存原始文件，请通过来源链接访问。'));
    return;
  }
  const url = `/api/papers/${encodeURIComponent(paper.id)}`;
  $('reader-footer').append(externalLink(url + '/original', '原始文件 ↗'));
  const documentData = await api(url + '/reader');
  if (request !== readerRequest) return;
  // Prefer the exact quotation next to the clicked citation over other passages.
  const quotes = [...paragraph.matchAll(/[“「\"]([^”」\"]{20,})[”」\"]/g)].map(m => m[1]);
  const normalized = (text) => {
    let value = ''; const offsets = [];
    for (let i = 0; i < text.length; i++) {
      for (const char of text[i].normalize('NFKC').toLowerCase()) {
        if (/[\p{L}\p{N}]/u.test(char)) { value += char; offsets.push(i); }
      }
    }
    return {value, offsets};
  };
  const quotedLocations = [];
  for (const page of documentData.pages) {
    const source = normalized(page.text);
    for (const quote of quotes) {
      const value = normalized(quote).value;
      const start = source.value.indexOf(value);
      if (value && start >= 0) quotedLocations.push({page: page.page, start: source.offsets[start], end: source.offsets[start + value.length - 1] + 1});
    }
  }
  if (quotedLocations.length) locations = quotedLocations;
  $('reader-hint').textContent = locations.length ? '已高亮引用依据，点击页码定位。' : '全文阅读；选中文字可提问。';
  for (const page of documentData.pages) {
    const section = el('section', 'source-page');
    section.id = `source-page-${page.page}`;
    section.append(el('h3', '', paper.format === 'pdf' ? `第 ${page.page} 页` : '原文'));
    const ranges = locations.filter(l => l.page === page.page).sort((a,b) => a.start - b.start);
    if (paper.format === 'pdf') {
      const sheet = el('div', 'pdf-sheet');
      sheet.style.aspectRatio = `${page.width} / ${page.height}`;
      const image = el('img');
      image.src = `${url}/pages/${page.page}.png`;
      image.alt = ''; image.loading = 'lazy'; image.draggable = false;
      const layer = el('div', 'pdf-text-layer');
      layer.setAttribute('aria-label', `第 ${page.page} 页文字`);
      for (const char of page.characters) {
        if (!char.box) { layer.append(document.createTextNode(char.text)); continue; }
        const [x0,y0,x1,y1] = char.box;
        const highlighted = ranges.some(r => char.offset >= r.start && char.offset < r.end);
        const span = el(highlighted ? 'mark' : 'span', 'pdf-char', char.text);
        Object.assign(span.style, {left: `${x0 / page.width * 100}%`, top: `${y0 / page.height * 100}%`,
          width: `${(x1-x0) / page.width * 100}%`, height: `${(y1-y0) / page.height * 100}%`,
          fontSize: `${(y1-y0) / page.width * 100}cqw`});
        layer.append(span);
      }
      sheet.append(image, layer);
      section.append(sheet);
    } else {
      const text = el('pre', 'source-text');
      let offset = 0;
      for (const range of ranges) {
        if (range.start < offset) continue;
        text.append(document.createTextNode(page.text.slice(offset, range.start)));
        text.append(el('mark', '', page.text.slice(range.start, range.end)));
        offset = range.end;
      }
      text.append(document.createTextNode(page.text.slice(offset)));
      section.append(text);
    }
    $('reader-content').append(section);
  }
  const targets = [...new Set(locations.map(l => l.page).concat(pages))];
  for (const page of targets) {
    const button = el('button', 'secondary', `第 ${page} 页`);
    button.onclick = () => $(`source-page-${page}`)?.scrollIntoView({block: 'start'});
    $('reader-footer').append(button);
  }
  const target = $('reader-content').querySelector('mark') || $(`source-page-${targets[0]}`);
  if (target) target.scrollIntoView({block: 'center'});
}
async function loadLibraryJobs() {
  const jobs = await api('/api/library/jobs');
  $('rebuild').disabled = jobs.some(pending);
  const signature = JSON.stringify(jobs);
  if (signature !== librarySignature) {
    librarySignature = signature;
    $('import-jobs').replaceChildren(...jobs.slice(0, 4).map(job => {
      const label = job.kind === 'index' ? '更新索引' : '导入文档';
      const text = job.status === 'queued' ? '已排队' : job.status === 'running' ? '正在处理…' : job.error || job.result?.message;
      return el('div', 'job-note' + (job.status === 'error' ? ' error' : ''), `${label} · ${text}`);
    }));
    await Promise.all([loadPapers(), loadStatus()]);
  }
}
async function importFiles(files) {
  notify();
  for (const file of files) {
    if (file.size > 50 * 1024 * 1024) throw new Error(`${file.name} 超过 50 MB。`);
    const body = new FormData();
    body.append('file', file);
    await api('/api/papers', {method: 'POST', body});
  }
  $('upload').value = '';
  await loadLibraryJobs();
}
$('new-session').onclick = action(newSession);
$('delete-session').onclick = action(async () => {
  if (!sessionId || !confirm('删除这个会话及其回答记录？论文文件会保留。')) return;
  await api(`/api/sessions/${sessionId}`, {method: 'DELETE'});
  closeStreams();
  sessionId = null;
  localStorage.removeItem('paperagent-session');
  turns = [];
  const sessions = await loadSessions();
  if (sessions.length) await selectSession(sessions[0].id);
  else { $('conversation').innerHTML = welcome; renderSessionMetrics(null); setView('chat'); updateComposer(); }
});
$('show-chat').onclick = () => setView('chat');
$('show-library').onclick = action(async () => { setView('library'); await Promise.all([loadPapers(), loadLibraryJobs()]); });
$('composer').onsubmit = action(sendQuestion);
$('question').onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('composer').requestSubmit();
  }
};
$('conversation').addEventListener('click', (event) => {
  const button = event.target.closest('[data-question]');
  if (button) { $('question').value = button.dataset.question; $('question').focus(); }
});
$('close-reader').onclick = () => {
  readerRequest++;
  $('reader').hidden = true;
  document.body.classList.remove('reading');
  $('reader-content').replaceChildren();
};
$('expand-reader').onclick = () => {
  const expanded = $('reader').classList.toggle('expanded');
  $('expand-reader').textContent = expanded ? '返回侧栏' : '放大阅读';
};
document.addEventListener('selectionchange', () => {
  const selection = window.getSelection();
  if (!selection.rangeCount || !$('reader-content').contains(selection.anchorNode) || !$('reader-content').contains(selection.focusNode)) return;
  selectedPassage = selection.toString().trim();
  $('ask-selection').disabled = !selectedPassage;
});
$('ask-selection').onclick = () => {
  if (!selectedPassage || !readerPaper) return;
  if (selectedPassage.length > 9000) { notify('选中的内容过长，请缩小到需要讨论的段落。'); return; }
  setView('chat');
  $('reader').classList.remove('expanded');
  $('expand-reader').textContent = '放大阅读';
  $('question').value = `关于论文《${readerPaper.title}》的以下原文：\n“${selectedPassage}”\n\n请解释这段话。`;
  $('question').focus();
};
$('paper-search').oninput = renderPapers;
$('upload').onchange = action(event => importFiles([...event.target.files]));
$('dropzone').ondragover = (event) => { event.preventDefault(); $('dropzone').classList.add('drag'); };
$('dropzone').ondragleave = () => $('dropzone').classList.remove('drag');
$('dropzone').ondrop = action(async (event) => { event.preventDefault(); $('dropzone').classList.remove('drag'); await importFiles([...event.dataTransfer.files]); });
$('rebuild').onclick = action(async () => {
  $('rebuild').disabled = true;
  try { await api('/api/library/index', {method: 'POST'}); await loadLibraryJobs(); }
  finally { await loadLibraryJobs(); }
});
async function poll() {
  try {
    const wasPending = turns.some(pending);
    if (sessionId) await loadConversation();
    if (wasPending && !turns.some(pending)) await Promise.all([loadSessions(), loadPapers(), loadStatus()]);
    if (activeView === 'library') await loadLibraryJobs();
  } catch (error) { notify(`连接中断：${error.message}。服务恢复后会自动重新连接。`); }
  setTimeout(poll, 1800);
}
function setOnlineMode(enabled) {
  $('online-enabled').checked = enabled;
  $('mode-label').textContent = enabled ? '联网模式 · arXiv' : '本地模式';
  localStorage.setItem('paperagent-online', String(enabled));
}
setOnlineMode(localStorage.getItem('paperagent-online') === 'true');
$('online-enabled').onchange = () => setOnlineMode($('online-enabled').checked);
updateComposer();
action(async () => {
  try {
    await Promise.all([loadStatus(), loadPapers()]);
    const sessions = await loadSessions();
    if (!sessions.some(s => s.id === sessionId)) sessionId = sessions[0]?.id || null;
    if (sessionId) await selectSession(sessionId);
    poll();
  } finally { changingSession = false; updateComposer(); }
})();

function setSidebar(collapsed) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  $('toggle-sidebar').setAttribute('aria-expanded', String(!collapsed));
  $('toggle-sidebar').title = collapsed ? '展开会话栏' : '收起会话栏';
  localStorage.setItem('paperagent-sidebar-collapsed', String(collapsed));
}
setSidebar(localStorage.getItem('paperagent-sidebar-collapsed') === 'true');
$('toggle-sidebar').onclick = () => setSidebar(!document.body.classList.contains('sidebar-collapsed'));
