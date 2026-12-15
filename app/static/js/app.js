const $ = id => document.getElementById(id);

let token = sessionStorage.getItem('needtoknow_token') || '';
let conversationId = null;

const toast = msg => { const el = $('toast'); el.textContent = msg; el.style.display = 'block'; setTimeout(() => el.style.display = 'none', 4000); };
const authHeaders = () => token ? { Authorization: `Bearer ${token}` } : {};

async function api(path, options = {}) {
  const res = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...authHeaders(), ...(options.headers || {}) } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Error(`${typeof data.detail === 'string' ? data.detail : 'Request failed'}${data.request_id ? ` (request ${data.request_id})` : ''}`);
  return data;
}

async function setToken(value) {
  token = value.trim();
  sessionStorage.setItem('needtoknow_token', token);
  conversationId = null;
  $('messages').replaceChildren();
  try {
    const me = await api('/api/me');
    $('whoami').textContent = `${me.subject} @ ${me.tenant} · ${me.groups.join(', ')}${me.is_admin ? ' · admin' : ''}`;
  } catch (e) { $('whoami').textContent = e.message; }
}

$('saveToken').onclick = () => setToken($('tokenInput').value);
if ($('demoUser')) {
  fetch('/api/dev/demo-tokens').then(r => r.ok ? r.json() : { users: [] }).then(({ users }) => {
    for (const u of users) {
      const o = document.createElement('option');
      o.value = u.token; o.textContent = `${u.sub} (${u.tenant}: ${u.groups.join(', ')})`;
      $('demoUser').append(o);
    }
  });
  $('demoUser').onchange = e => { if (e.target.value) { $('tokenInput').value = e.target.value; setToken(e.target.value); } };
}
if (token) { $('tokenInput').value = token; setToken(token); }

$('newChat').onclick = () => { conversationId = null; $('messages').replaceChildren(); toast('Started a new conversation'); };

function view(name) {
  ['chat', 'docs', 'approval', 'admin'].forEach(x => { $(x + 'View').classList.toggle('hidden', x !== name); $(x + 'Tab').classList.toggle('active', x === name); });
  $('heading').textContent = { chat: "Ask your organization's knowledge", docs: 'Document management', approval: 'Approval requests', admin: 'Operational overview' }[name];
  if (name === 'docs') loadDocs();
  if (name === 'admin') loadMetrics();
  if (name === 'approval') loadApprovals();
}
$('chatTab').onclick = () => view('chat'); $('docsTab').onclick = () => view('docs');
$('adminTab').onclick = () => view('admin'); $('approvalTab').onclick = () => view('approval');
$('refreshApprovals').onclick = loadApprovals;

function addMessage(content, kind) {
  const el = document.createElement('div');
  el.className = 'message ' + kind;
  const body = document.createElement('div');
  body.textContent = content;
  el.append(body);
  $('messages').append(el);
  $('messages').scrollTo({ top: $('messages').scrollHeight, behavior: 'smooth' });
  return { el, body };
}

function renderSources(el, sources, trace) {
  if (sources.length) {
    const wrap = document.createElement('div'); wrap.className = 'sources';
    for (const s of sources) {
      const d = document.createElement('details'); const title = document.createElement('summary');
      title.textContent = `[${s.label}] ${s.title} — page ${s.page} · doc ${s.document_id}`;
      const excerpt = document.createElement('p'); excerpt.textContent = s.excerpt;
      d.append(title, excerpt); wrap.append(d);
    }
    const fb = document.createElement('button'); fb.textContent = 'Helpful';
    fb.onclick = async () => { try { await api('/api/feedback', { method: 'POST', body: JSON.stringify({ rating: 1, document_id: sources[0].document_id }) }); toast('Feedback saved'); } catch (e) { toast(e.message); } };
    el.append(wrap, fb);
  }
  if (trace?.length) {
    const t = document.createElement('div'); t.className = 'trace';
    t.textContent = trace.map(n => `${n.node} ${n.ms}ms${n.retries ? ` (${n.retries} retries)` : ''}`).join(' → ');
    el.append(t);
  }
}

async function streamChat(question) {
  const { el, body } = addMessage('Searching documents you are authorized to see…', 'assistant');
  const res = await fetch('/api/chat/stream', {
    method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({ question, conversation_id: conversationId }),
  });
  if (res.status === 409) { el.remove(); return 'needs_approval'; }
  if (!res.ok) { const d = await res.json().catch(() => ({})); body.textContent = d.detail || 'Request failed'; return; }
  const reader = res.body.getReader(); const decoder = new TextDecoder();
  let buffer = '', meta = null, started = false;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, idx); buffer = buffer.slice(idx + 2);
      const event = block.match(/^event: (.*)$/m)?.[1]; const data = JSON.parse(block.match(/^data: (.*)$/m)?.[1] || '{}');
      if (event === 'meta') { meta = data; conversationId = data.conversation_id; }
      else if (event === 'token') { if (!started) { body.textContent = ''; started = true; } body.textContent += data.text; }
      else if (event === 'error') { body.textContent = `${data.detail} (request ${data.request_id})`; }
      else if (event === 'done') {
        body.textContent = data.answer;
        renderSources(el, data.status === 'answered' ? meta.sources : [], meta.trace);
      }
    }
  }
}

$('chatForm').onsubmit = async e => {
  e.preventDefault();
  const q = $('question').value.trim(); if (!q) return;
  if (!token) { toast('Paste or pick a token first'); return; }
  addMessage(q, 'user'); $('question').value = '';
  try {
    if (await streamChat(q) === 'needs_approval') {
      const r = await api('/api/chat', { method: 'POST', body: JSON.stringify({ question: q, conversation_id: conversationId }) });
      const { el } = addMessage(r.answer, 'assistant');
      if (r.status === 'pending_approval') { const b = document.createElement('button'); b.textContent = 'Review approval request →'; b.onclick = () => view('approval'); el.append(b); }
    }
  } catch (err) { addMessage(err.message, 'assistant'); }
};
document.querySelectorAll('[data-q]').forEach(b => b.onclick = () => { $('question').value = b.dataset.q; $('question').focus(); });

async function loadDocs() {
  try {
    const r = await api('/api/documents');
    $('docs').replaceChildren(...r.documents.map(d => { const row = document.createElement('div'); row.textContent = `${d.title} — ${d.status} (v${d.current_version}) · groups: ${d.allowed_groups.join(', ')}`; return row; }));
  } catch (e) { $('docs').textContent = e.message; }
}

async function loadMetrics() {
  try { $('metrics').textContent = JSON.stringify(await api('/api/admin/metrics'), null, 2); $('guardrailMetrics').textContent = JSON.stringify(await api('/api/admin/guardrails'), null, 2); }
  catch (e) { $('metrics').textContent = e.message; $('guardrailMetrics').textContent = ''; }
}

async function pollJob(jobId) {
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 2000));
    const j = await api(`/api/documents/jobs/${jobId}`);
    if (j.status === 'succeeded') { toast('Document indexed'); loadDocs(); return; }
    if (j.status === 'failed') { toast(`Ingestion failed (${j.error || 'see server logs'})`); loadDocs(); return; }
  }
  toast('Still processing; check the Documents tab later');
}

$('uploadForm').onsubmit = async e => {
  e.preventDefault();
  const f = $('file').files[0]; if (!f) return;
  if (f.size > 10485760) { toast('Maximum file size is 10 MB'); return; }
  try {
    const r = await api('/api/documents/uploads', { method: 'POST', body: JSON.stringify({ filename: f.name }) });
    const up = await fetch(r.upload_url, { method: 'PUT', headers: r.headers, body: f });
    if (!up.ok) throw Error('S3 upload failed');
    const job = await api('/api/documents/complete', { method: 'POST', body: JSON.stringify({ document_id: r.document_id }) });
    toast(`Uploaded. Visible to: ${r.allowed_groups.join(', ')}. Indexing in background…`);
    loadDocs();
    if (job.job_id) pollJob(job.job_id);
  } catch (err) { toast(err.message); }
};

async function loadApprovals() {
  const root = $('approvalList'); root.textContent = 'Loading approvals...';
  try {
    const { approvals } = await api('/api/approvals');
    const pending = approvals.filter(a => a.status === 'pending').length;
    $('approvalSummary').textContent = `${pending} pending · ${approvals.length} total (most recent 100)`;
    root.replaceChildren();
    if (!approvals.length) { root.textContent = 'No approval requests yet. Try asking the assistant to delete a document.'; return; }
    for (const a of approvals) {
      const card = document.createElement('article'); card.className = 'approval-card';
      const header = document.createElement('div'); header.className = 'approval-header';
      const title = document.createElement('strong'); title.textContent = a.question;
      const badge = document.createElement('span'); badge.className = 'approval-status ' + a.status; badge.textContent = a.status;
      header.append(title, badge); card.append(header);
      const meta = document.createElement('p'); meta.textContent = `Requested by ${a.requester} · ${new Date(a.created_at).toLocaleString()}`; card.append(meta);
      if (a.status === 'pending') {
        const actions = document.createElement('div'); actions.className = 'approval-actions';
        for (const [label, approve] of [['Approve', true], ['Reject', false]]) {
          const button = document.createElement('button'); button.textContent = label; button.className = approve ? 'approve-button' : 'reject-button';
          button.onclick = async () => {
            if (!confirm(`${label} this request? This records a decision only and does not execute the action.`)) return;
            button.disabled = true;
            try { const r = await api(`/api/approvals/${encodeURIComponent(a.id)}/decision`, { method: 'POST', body: JSON.stringify({ approve }) }); toast(`Request ${r.status}. No action executed.`); await loadApprovals(); }
            catch (e) { toast(e.message); button.disabled = false; }
          };
          actions.append(button);
        }
        card.append(actions);
      } else {
        const info = document.createElement('p'); info.textContent = `Reviewed by ${a.reviewer || 'unknown'} · ${a.reviewed_at ? new Date(a.reviewed_at).toLocaleString() : ''} · No action executed`; card.append(info);
      }
      root.append(card);
    }
  } catch (e) { root.textContent = `Unable to load approvals: ${e.message}`; }
}
