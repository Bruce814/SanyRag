const hero = document.getElementById('hero');
const stage = document.getElementById('stage');
const threadScroll = document.getElementById('chat');
const thread = document.getElementById('thread');
const dock = document.getElementById('composer-dock');
const composerArea = document.getElementById('composer-area');
const composer = document.getElementById('composer');
const input = document.getElementById('q');
const send = document.getElementById('send');
const newChat = document.getElementById('new-chat');

const TYPE_LABEL = {
  markdown: '新闻',
  news: '新闻',
  pdf: '产品 PDF',
  product: '产品 PDF',
  video: '视频'
};
const NODE_LABEL = {
  request: '请求',
  dispatch: '并行调度',
  cache: '缓存检测',
  precheck: '意图路由',
  rewrite: '查询改写',
  retrieve: '知识召回',
  rerank: '相关性重排',
  assemble: '上下文组装',
  generate: '流式生成',
  evidence: '证据判定',
  respond: '响应'
};
const KIND_LABEL = {
  request: '请求',
  parallel: '并行',
  cache: '缓存',
  llm: 'LLM',
  retrieval: '检索',
  rerank: '重排',
  context: '上下文',
  decision: '判定',
  respond: '响应',
  node: '节点'
};
const history = [];
let busy = false;
let controller = null;
let chatEpoch = 0;
let traceDrawer = null;
let currentTrace = null;
let traceCopyTimer = null;

function esc(text) {
  return String(text ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function renderText(text, sources) {
  const html = esc(text).replace(/\[(\d+)\]/g, (match, number) => {
    const source = sources && sources[Number(number) - 1];
    if (!source || !source.href) return match;
    return '<a class="cite" href="' + esc(source.href) +
      '" target="_blank" rel="noopener">[' + number + ']</a>';
  });
  return html.split(/\n{2,}/).map(block =>
    '<p>' + block.replace(/\n/g, '<br>') + '</p>').join('');
}

function scrollThread() {
  requestAnimationFrame(() => {
    threadScroll.scrollTop = threadScroll.scrollHeight;
  });
}

function enterChat() {
  if (!hero.hidden) {
    hero.hidden = true;
    threadScroll.hidden = false;
    dock.appendChild(composerArea);
    input.focus();
  }
}

async function resetChat() {
  chatEpoch += 1;
  if (controller) controller.abort();
  controller = null;
  history.length = 0;
  thread.replaceChildren();
  threadScroll.hidden = true;
  hero.hidden = false;
  document.getElementById('composer-home').appendChild(composerArea);
  input.value = '';
  autosize();
  setBusy(true);
  try {
    await fetch('/api/chat', { method: 'DELETE' });
  } catch (err) {
    // 清空失败不阻塞本地重置
  } finally {
    setBusy(false);
    input.focus();
  }
}

function addUser(text) {
  const row = document.createElement('div');
  row.className = 'message user';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.textContent = text;
  row.appendChild(bubble);
  thread.appendChild(row);
  scrollThread();
}

function addAnswer() {
  const message = document.createElement('div');
  message.className = 'message ai';

  const status = document.createElement('div');
  status.className = 'answer-status';
  status.setAttribute('role', 'status');
  const spinner = document.createElement('span');
  spinner.className = 'spinner';
  spinner.setAttribute('aria-hidden', 'true');
  const statusText = document.createElement('span');
  statusText.textContent = '正在检索知识库…';
  status.append(spinner, statusText);

  const content = document.createElement('div');
  content.className = 'answer-text';
  message.append(status, content);
  thread.appendChild(message);
  scrollThread();
  return { message, status, statusText, content };
}

function sourceCard(source, index) {
  const card = document.createElement('div');
  card.className = 'source-card';
  const label = TYPE_LABEL[source.doc_type] || '资料';
  const titleText = source.title || '未命名资料';
  const titleHtml = source.href
    ? '<a href="' + esc(source.href) + '" target="_blank" rel="noopener">' +
      esc(titleText) + '</a>'
    : esc(titleText);
  const link = source.source_url || source.href;
  const linkLabel = source.source_url ? '查看原文' : '打开文件';

  card.innerHTML =
    '<div class="source-head">' +
      '<span class="source-tag">[' + (index + 1) + '] ' + esc(label) + '</span>' +
      '<span class="source-title">' + titleHtml + '</span>' +
      (source.location
        ? '<span class="source-loc">' + esc(source.location) + '</span>'
        : '') +
    '</div>' +
    (source.snippet
      ? '<p class="source-snippet">' + esc(source.snippet) + '</p>'
      : '') +
    (link
      ? '<div class="source-foot"><a class="source-link" href="' +
        esc(link) + '" target="_blank" rel="noopener">' + linkLabel +
        '</a></div>'
      : '');
  return card;
}

function addSources(message, sources) {
  if (!sources || !sources.length) return;

  const box = document.createElement('div');
  box.className = 'sources';
  const summary = document.createElement('div');
  summary.className = 'sources-summary';
  const title = document.createElement('span');
  title.className = 'sources-title';
  title.textContent = '参考来源 ' + sources.length;
  const chips = document.createElement('div');
  chips.className = 'source-chips';

  sources.forEach((source, index) => {
    const chip = document.createElement(source.href ? 'a' : 'span');
    chip.className = 'source-chip';
    if (source.href) {
      chip.href = source.href;
      chip.target = '_blank';
      chip.rel = 'noopener';
    }
    chip.textContent = '[' + (index + 1) + '] ' +
      (source.title || '未命名资料');
    chips.appendChild(chip);
  });

  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'source-toggle';
  toggle.textContent = '详情';
  toggle.setAttribute('aria-expanded', 'false');

  const details = document.createElement('div');
  details.className = 'source-list';
  details.hidden = true;
  sources.forEach((source, index) => {
    details.appendChild(sourceCard(source, index));
  });

  toggle.addEventListener('click', () => {
    const open = details.hidden;
    details.hidden = !open;
    toggle.textContent = open ? '收起' : '详情';
    toggle.setAttribute('aria-expanded', String(open));
    if (open) scrollThread();
  });

  summary.append(title, chips, toggle);
  box.append(summary, details);
  message.appendChild(box);
  scrollThread();
}

function showSources(message, content, type, sources) {
  const hasCitations = /\[\d+\]/.test(content || '');
  if (type !== 'UNSUPPORT' || hasCitations) {
    addSources(message, sources || []);
  }
}

function renderAssistant(content, type, sources, traceId) {
  const answer = addAnswer();
  answer.status.hidden = true;
  answer.content.innerHTML = renderText(content, sources || []);
  showSources(answer.message, content, type, sources);
  if (traceId) addTraceButton(answer.message, { trace_id: traceId });
  return answer;
}

function formatMs(value) {
  const ms = Number(value) || 0;
  return ms >= 1000 ? (ms / 1000).toFixed(2) + 's' : Math.round(ms) + 'ms';
}

function clip(value, limit = 90) {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  return text.length > limit ? text.slice(0, limit - 1) + '…' : text;
}

function spanSummary(span, parallel) {
  const out = span.output || {};
  const extra = span.extra || {};
  const input = span.input || {};
  switch (span.name) {
    case 'request':
      return '类型 ' + (out.reply_type || '-') + ' · 类别 ' +
        (out.category || '-') + ' · ' +
        (out.cached ? '缓存命中' : '未命中');
    case 'dispatch': {
      const saved = parallel
        ? ' · 并行节省 ' + formatMs(parallel.saved_ms) : '';
      return '缓存命中 ' + (out.cache_hit ? '是' : '否') +
        ' · 类别 ' + (out.category || '-') + saved;
    }
    case 'cache':
      return '命中 ' + (out.hit ? '是' : '否') + ' · 相似度 ' +
        (out.score ?? 0) +
        (out.matched ? ' · ' + clip(out.matched, 24) : '');
    case 'precheck':
      return '类别 ' + (out.category || '-') + ' · 原始输出 ' +
        clip(out.raw_output || '-', 28);
    case 'rewrite': {
      if (extra.skipped) return '跳过（单轮问题）';
      const queries = out.queries || [];
      return queries.length
        ? '改写 ' + queries.length + ' 条：' + clip(queries.join(' / '), 100)
        : '无改写结果';
    }
    case 'retrieve': {
      const documents = out.documents || [];
      const top = documents.slice(0, 2).map(document =>
        (document.title || '') + (document.location || '')).join(' / ');
      return '召回 ' + documents.length + ' 条' +
        (top ? ' · ' + clip(top, 80) : '');
    }
    case 'assemble':
      return '来源 ' + (out.sources || []).length + ' 条 · 上下文 ' +
        (out.context_chars || 0) + ' 字' +
        (out.dropped ? ' · 丢弃 ' + out.dropped + ' 条' : '');
    case 'generate': {
      const citations = (out.citations || []).join(',') || '无';
      return '类型 ' + (out.reply_type || '-') + ' · 引用 ' + citations +
        ' · 首字 ' + formatMs(extra.first_token_ms) +
        ' · ' + (extra.delta_count || 0) + ' 段';
    }
    case 'evidence':
      return '证据' + (out.sufficient ? '充分' : '不足');
    case 'respond':
      return '动作 ' + (input.action || '-') + ' · 回答 ' +
        (out.answer_chars || 0) + ' 字';
    default:
      return '状态 ' + (span.status || '-');
  }
}

function addTraceButton(message, result) {
  if (!result) return;
  const trace = result.trace || null;
  const traceId = result.trace_id || (trace && trace.trace_id) || '';
  if (!trace && !traceId) return;

  const row = document.createElement('div');
  row.className = 'trace-row';
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'trace-button';
  button.setAttribute('aria-haspopup', 'dialog');
  button.title = '查看本次回答各节点的耗时、输出与 Token';
  button.innerHTML =
    '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">' +
    '<path d="M2.5 3.5h11M2.5 8h7M2.5 12.5h11" fill="none" ' +
    'stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/>' +
    '</svg>';
  const label = document.createElement('span');
  const count = trace && Array.isArray(trace.spans) ? trace.spans.length : 0;
  const duration = trace ? trace.duration_ms : 0;
  label.textContent = '执行轨迹' +
    (count ? ' · ' + count + ' 节点' : '') +
    (duration ? ' · ' + formatMs(duration) : '');
  button.appendChild(label);
  button.addEventListener('click', () => openTrace(trace, traceId));
  row.appendChild(button);
  message.appendChild(row);
  scrollThread();
}

function ensureTraceDrawer() {
  if (traceDrawer) return traceDrawer;
  const overlay = document.createElement('div');
  overlay.className = 'trace-overlay';
  overlay.hidden = true;
  overlay.innerHTML =
    '<section class="trace-panel" role="dialog" aria-modal="true" ' +
    'aria-labelledby="trace-title">' +
      '<header class="trace-head">' +
        '<div class="trace-head-copy">' +
          '<h2 id="trace-title">执行轨迹</h2>' +
          '<p class="trace-sub" id="trace-sub"></p>' +
        '</div>' +
        '<div class="trace-actions">' +
          '<button type="button" class="trace-action" id="trace-copy">' +
          '复制 JSON</button>' +
          '<button type="button" class="trace-close" id="trace-close" ' +
          'aria-label="关闭轨迹">×</button>' +
        '</div>' +
      '</header>' +
      '<div class="trace-body" id="trace-body"></div>' +
    '</section>';
  document.body.appendChild(overlay);
  traceDrawer = {
    overlay,
    body: overlay.querySelector('#trace-body'),
    sub: overlay.querySelector('#trace-sub'),
    close: overlay.querySelector('#trace-close'),
    copy: overlay.querySelector('#trace-copy'),
    lastFocus: null
  };
  traceDrawer.close.addEventListener('click', closeTrace);
  traceDrawer.copy.addEventListener('click', copyTrace);
  overlay.addEventListener('click', event => {
    if (event.target === overlay) closeTrace();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !overlay.hidden) closeTrace();
  });
  return traceDrawer;
}

async function openTrace(trace, traceId) {
  const drawer = ensureTraceDrawer();
  drawer.lastFocus = document.activeElement;
  drawer.overlay.hidden = false;
  document.body.classList.add('trace-open');
  drawer.close.focus();
  if (trace) {
    renderTrace(trace);
    return;
  }
  renderTraceLoading();
  try {
    const response = await fetch('/api/trace/' + encodeURIComponent(traceId));
    if (!response.ok) {
      throw new Error(response.status === 404
        ? '轨迹不存在或已清理' : 'HTTP ' + response.status);
    }
    renderTrace(await response.json());
  } catch (err) {
    renderTraceError(err.message);
  }
}

function closeTrace() {
  if (!traceDrawer || traceDrawer.overlay.hidden) return;
  traceDrawer.overlay.hidden = true;
  document.body.classList.remove('trace-open');
  if (traceDrawer.lastFocus && traceDrawer.lastFocus.focus) {
    traceDrawer.lastFocus.focus();
  }
}

function renderTraceLoading() {
  traceDrawer.sub.textContent = '正在读取落盘轨迹…';
  traceDrawer.body.replaceChildren();
  const loading = document.createElement('div');
  loading.className = 'trace-loading';
  const spinner = document.createElement('span');
  spinner.className = 'spinner';
  loading.append(spinner, document.createTextNode('正在加载轨迹…'));
  traceDrawer.body.appendChild(loading);
}

function renderTraceError(message) {
  traceDrawer.body.replaceChildren();
  const error = document.createElement('div');
  error.className = 'answer-error';
  error.textContent = '轨迹加载失败：' + message;
  traceDrawer.body.appendChild(error);
}

function traceChip(label, value, tone) {
  const chip = document.createElement('span');
  chip.className = 'trace-chip' + (tone ? ' ' + tone : '');
  chip.appendChild(document.createTextNode(label + ' '));
  const strong = document.createElement('strong');
  strong.textContent = String(value);
  chip.appendChild(strong);
  return chip;
}

function traceDepth(span, byId) {
  let depth = 0;
  let parent = byId[span.parent_id];
  const seen = new Set();
  while (parent && depth < 6 && !seen.has(parent.span_id)) {
    seen.add(parent.span_id);
    depth += 1;
    parent = byId[parent.parent_id];
  }
  return depth;
}

function renderTraceNode(span, index, byId, maxDuration, parallel) {
  const item = document.createElement('details');
  item.className = 'trace-node' + (span.status === 'error' ? ' is-error' : '');
  item.style.setProperty('--depth', String(traceDepth(span, byId)));

  const row = document.createElement('summary');
  row.className = 'trace-node-row';

  const line = document.createElement('span');
  line.className = 'trace-node-line';
  const number = document.createElement('span');
  number.className = 'trace-index';
  number.textContent = String(index + 1).padStart(2, '0');
  const label = document.createElement('span');
  label.className = 'trace-label';
  label.textContent = NODE_LABEL[span.name] || span.name;
  const kind = document.createElement('span');
  kind.className = 'trace-kind trace-kind-' + (span.kind || 'node');
  kind.textContent = KIND_LABEL[span.kind] || span.kind || '节点';
  const duration = document.createElement('span');
  duration.className = 'trace-dur';
  duration.textContent = formatMs(span.duration_ms);
  line.append(number, label, kind);
  if (span.status === 'error') {
    const status = document.createElement('span');
    status.className = 'trace-kind is-error';
    status.textContent = '异常';
    line.appendChild(status);
  }
  const token = document.createElement('span');
  token.className = 'trace-token';
  const usage = span.usage || {};
  if (usage.total_tokens) {
    token.textContent = usage.total_tokens + ' tok';
    token.title = '输入 ' + (usage.input_tokens || 0) +
      ' / 输出 ' + (usage.output_tokens || 0) +
      ' / 总 ' + usage.total_tokens;
  }
  line.append(duration, token);

  const output = document.createElement('span');
  output.className = 'trace-node-out';
  output.textContent = spanSummary(span, parallel);

  const bar = document.createElement('span');
  bar.className = 'trace-bar';
  const fill = document.createElement('span');
  const ratio = (Number(span.duration_ms) || 0) / maxDuration;
  fill.style.width = Math.max(2, ratio * 100) + '%';
  bar.appendChild(fill);

  row.append(line, output, bar);

  const json = document.createElement('pre');
  json.className = 'trace-json';
  json.textContent = JSON.stringify({
    name: span.name,
    kind: span.kind,
    status: span.status,
    error: span.error,
    duration_ms: span.duration_ms,
    parent: span.parent,
    input: span.input,
    output: span.output,
    usage: span.usage,
    extra: span.extra
  }, null, 2);

  item.addEventListener('toggle', () => {
    if (item.open) {
      item.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  });

  item.append(row, json);
  return item;
}

function renderTrace(trace) {
  currentTrace = trace;
  const spans = Array.isArray(trace.spans) ? trace.spans : [];
  const summary = trace.summary || {};
  const usage = summary.usage || {};
  const parallel = (summary.parallel || [])[0] || null;

  traceDrawer.sub.textContent = (trace.trace_id || '') +
    (trace.started_at ? ' · ' + trace.started_at : '');
  traceDrawer.body.replaceChildren();

  const meta = document.createElement('div');
  meta.className = 'trace-meta';
  meta.append(
    traceChip('总耗时', formatMs(trace.duration_ms)),
    traceChip('LLM', (summary.llm_calls || 0) + ' 次'),
    traceChip('Token', usage.total_tokens || 0),
    traceChip('缓存', trace.output && trace.output.cached ? '命中' : '未命中'),
    traceChip('类别', (trace.output && trace.output.category) || '-'),
    traceChip('状态', trace.status || 'ok',
      trace.status === 'error' ? 'is-error' : 'is-ok')
  );
  if (parallel) {
    meta.appendChild(traceChip('并行节省', formatMs(parallel.saved_ms)));
  }
  traceDrawer.body.appendChild(meta);

  if (summary.path && summary.path.length) {
    const path = document.createElement('p');
    path.className = 'trace-path';
    const code = document.createElement('code');
    code.textContent = summary.path.join(' → ');
    path.appendChild(code);
    traceDrawer.body.appendChild(path);
  }

  const list = document.createElement('div');
  list.className = 'trace-nodes';
  const byId = {};
  spans.forEach(span => { byId[span.span_id] = span; });
  const maxDuration = Math.max(
    1, ...spans.map(span => Number(span.duration_ms) || 0));
  spans.forEach((span, index) => {
    const lane = parallel && parallel.name === span.name ? parallel : null;
    list.appendChild(
      renderTraceNode(span, index, byId, maxDuration, lane));
  });
  traceDrawer.body.appendChild(list);
  traceDrawer.body.scrollTop = 0;
}

async function copyTrace() {
  if (!currentTrace) return;
  const text = JSON.stringify(currentTrace, null, 2);
  let copied = false;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      copied = true;
    }
  } catch (err) {
    copied = false;
  }
  if (!copied) {
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    try {
      copied = document.execCommand('copy');
    } catch (err) {
      copied = false;
    }
    area.remove();
  }
  if (!traceDrawer) return;
  traceDrawer.copy.textContent = copied ? '已复制' : '复制失败';
  clearTimeout(traceCopyTimer);
  traceCopyTimer = setTimeout(() => {
    if (traceDrawer) traceDrawer.copy.textContent = '复制 JSON';
  }, 1500);
}

async function loadStoredChat() {
  const epoch = chatEpoch;
  setBusy(true);
  try {
    const response = await fetch('/api/chat');
    if (!response.ok) throw new Error('HTTP ' + response.status);
    if (epoch !== chatEpoch) return;
    const data = await response.json();
    if (epoch !== chatEpoch) return;
    const messages = Array.isArray(data.messages) ? data.messages : [];
    if (!messages.length) return;
    enterChat();
    messages.forEach(message => {
      if (message.role === 'user') {
        addUser(message.content);
        history.push({ role: 'user', content: message.content });
      } else if (message.role === 'assistant') {
        renderAssistant(message.content, message.type,
          message.sources || [], message.trace_id);
        history.push({ role: 'assistant', content: message.content });
      }
    });
    scrollThread();
  } catch (err) {
    // 读取失败时从空会话开始
  } finally {
    if (epoch === chatEpoch) {
      setBusy(false);
      input.focus();
    }
  }
}

function setBusy(value) {
  busy = value;
  send.disabled = value;
}

function autosize() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 132) + 'px';
}

function handleEvent(event, answer, state) {
  if (event.event === 'meta') {
    state.sources = event.sources || [];
    answer.statusText.textContent = '正在生成回答…';
  } else if (event.event === 'delta') {
    state.started = true;
    answer.status.hidden = true;
    state.answer += event.text;
    answer.content.classList.add('is-streaming');
    answer.content.innerHTML = renderText(state.answer, state.sources);
    scrollThread();
  } else if (event.event === 'done') {
    state.result = event.result;
  } else if (event.event === 'error') {
    throw new Error(event.error || '生成失败');
  }
}

async function ask(question) {
  const text = question.trim();
  if (!text || busy) return;

  enterChat();
  addUser(text);
  input.value = '';
  autosize();
  setBusy(true);

  const answer = addAnswer();
  const state = { answer: '', sources: [], result: null };
  const requestController = new AbortController();
  controller = requestController;

  try {
    const response = await fetch('/api/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: text, k: 5, history: history.slice(-20) }),
      signal: requestController.signal
    });
    if (!response.ok) throw new Error('HTTP ' + response.status);

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (line.trim()) handleEvent(JSON.parse(line), answer, state);
      }
    }
    if (buffer.trim()) handleEvent(JSON.parse(buffer), answer, state);
    if (!state.result) throw new Error('没有收到完整回答');

    answer.status.hidden = true;
    answer.content.classList.remove('is-streaming');
    answer.content.innerHTML = renderText(state.result.answer, state.result.sources);
    showSources(answer.message, state.result.answer, state.result.type,
      state.result.sources);
    addTraceButton(answer.message, state.result);
    history.push({ role: 'user', content: text });
    history.push({ role: 'assistant', content: state.result.answer });
    scrollThread();
  } catch (err) {
    if (err.name === 'AbortError') return;
    answer.status.hidden = true;
    answer.content.classList.remove('is-streaming');
    answer.content.innerHTML =
      '<div class="answer-error" role="alert">请求失败：' + esc(err.message) + '</div>';
    scrollThread();
  } finally {
    if (controller === requestController) {
      controller = null;
      setBusy(false);
      input.focus();
    }
  }
}

composer.addEventListener('submit', event => {
  event.preventDefault();
  ask(input.value);
});

input.addEventListener('input', autosize);
input.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey &&
      !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    ask(input.value);
  }
});

newChat.addEventListener('click', resetChat);
document.querySelectorAll('.sample').forEach(button => {
  button.addEventListener('click', () => ask(button.textContent));
});

autosize();
loadStoredChat();
