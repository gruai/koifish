static const char* UI_HTML = R"~~~(<!doctype html>
<html><head><meta charset="utf-8"><title>Strata</title>
<style>
:root{--bg:#f8fafc;--card:#fff;--line:#e2e8f0;--text:#27272a;--mute:#71717a;--green:#10b981;--err:#b4182d;--errbg:#fdecee}
.dark{--bg:#0f1115;--card:#191c22;--line:#2c313a;--text:#e5e7eb;--mute:#9ca3af;--errbg:#3a1c22;--err:#ff9aa8}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--text);font:15px/1.6 Outfit,Ubuntu,system-ui,sans-serif}
button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:5px 14px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
header{display:flex;align-items:center;gap:24px;padding:10px 22px;background:var(--card);border-bottom:1px solid var(--line)}
.logo{font-size:19px;font-weight:800}
nav{display:flex;gap:4px;padding:4px;border:1px solid var(--line);border-radius:14px}
nav button{border:0;background:none;color:var(--mute)}
nav button.on{color:var(--text);font-weight:700;box-shadow:0 1px 6px #0002}
#status{margin-left:auto;border:1px solid var(--line);border-radius:20px;padding:3px 14px;color:var(--mute)}
#load{min-width:110px;font-weight:700}
main{flex:1;overflow:auto;padding:28px 22px}
.col{max-width:900px;margin:auto}
.user{margin:18px 0;text-align:right}
.user div{display:inline-block;text-align:left;background:var(--green);color:#fff;padding:10px 16px;border-radius:20px 20px 4px 20px;white-space:pre-wrap;max-width:85%;overflow-wrap:anywhere}
.user small{display:block;color:var(--mute)}
.bot{max-width:88%;margin:14px 0}
.box,details{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:4px 16px;margin-bottom:6px;overflow-wrap:anywhere}
details{padding:9px 16px;color:var(--mute)}details div{white-space:pre-wrap}
.error{background:var(--errbg);color:var(--err);border-radius:12px;padding:9px 14px;margin:10px 0}
.text{white-space:pre-wrap;margin:10px 0}
code{font-family:'Ubuntu Mono',monospace;background:#8882;border-radius:5px;padding:1px 5px}
.code{background:#1c1f24;color:#e5e7eb;border-radius:14px;margin:10px 0;overflow:hidden}
.code>div{display:flex;justify-content:space-between;padding:8px 16px;border-bottom:1px solid #fff2;color:#9ca3af}
.code button{background:none;border:0;padding:0}
pre{margin:0;padding:14px 16px;overflow:auto}pre code{background:none;padding:0}
footer{padding:0 22px 20px}
.composer{max-width:1100px;margin:auto;background:var(--card);border:1px solid #4361d8;border-radius:22px;padding:14px 18px;box-shadow:0 6px 24px #0001}
textarea,input,select{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:5px 8px}
#input{width:100%;border:0;outline:0;resize:none}
.tools{display:flex;gap:8px;align-items:center}
.hint{margin-left:auto;color:var(--mute);font-size:13px}
#send{background:var(--green);color:#fff;border:0;min-width:56px;height:44px}
#settings{display:grid;grid-template-columns:130px 1fr;gap:8px;margin-bottom:12px}
.panel pre{background:var(--card);border:1px solid var(--line);border-radius:14px;white-space:pre-wrap}
</style></head><body>
<header>
  <span class="logo">Strata</span>
  <nav><button class="on" data-tab="chatTab">💬 Chat</button><button data-tab="monitor">📈 Monitor</button><button data-tab="about">ⓘ About</button></nav>
  <span id="status">● Connecting</span>
  <button id="load" disabled>Unload</button>
  <button id="theme" title="Toggle theme">☾</button>
</header>
<main>
  <div id="chatTab" class="col tab"></div>
  <div id="monitor" class="col tab panel" hidden><h3>Monitor</h3><pre id="metrics"></pre></div>
  <div id="about" class="col tab panel" hidden><h3>About</h3><p>Strata desktop client built with webview.</p><pre id="props"></pre></div>
</main>
<footer><div class="composer">
  <div id="settings" hidden>
    <label>System prompt</label><textarea id="system" rows="2"></textarea>
    <label>Temperature</label><input id="temp" type="number" min="0" max="2" step="0.1" placeholder="server default">
    <label>Max tokens</label><input id="max" type="number" min="1" placeholder="server default">
    <label>Thinking</label><select id="effort"><option value="">server default</option><option>none</option><option>low</option><option>medium</option><option>high</option></select>
  </div>
  <div id="files" class="hint"></div>
  <textarea id="input" rows="2" placeholder="Ask anything…"></textarea>
  <div class="tools">
    <button id="attach" title="Attach text file">📎</button>
    <button id="fresh" title="New chat">＋</button>
    <button id="save" title="Save to Downloads">⤓</button>
    <button id="gear">⚙ Chat settings</button>
    <span class="hint" id="note">Shift+Enter: new line</span>
    <button id="send">➤</button>
  </div>
  <input id="picker" type="file" multiple hidden>
</div></footer>
<script>
const $ = id => document.getElementById(id);
let history = [], attached = [], busy = false, current = null, loaded = true;

const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

// Minimal, safe Markdown: fenced code, inline code, bold.
function render(md) {
  return md.split('```').map((part, i) => {
    if (i % 2) {
      const nl = part.indexOf('\n');
      const lang = nl < 0 ? '' : part.slice(0, nl);
      const code = part.slice(nl + 1).replace(/\n$/, '');
      return `<div class="code"><div><span>${esc(lang || 'code')}</span><button class="copy" title="Copy">⧉</button></div><pre><code>${esc(code)}</code></pre></div>`;
    }
    const t = part.trim();
    return t && `<div class="text">${esc(t).replace(/`([^`\n]+)`/g, '<code>$1</code>').replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>')}</div>`;
  }).join('');
}

function add(cls, html) {
  const d = document.createElement('div');
  d.className = cls; d.innerHTML = html;
  $('chatTab').appendChild(d);
  document.querySelector('main').scrollTop = 1e9;
  return d;
}

window.onChunk = line => {
  if (!current || !line.startsWith('data:')) return;
  const data = line.slice(5).trim();
  if (data === '[DONE]') return;
  let j; try { j = JSON.parse(data); } catch { return; }
  if (j.error) { current.error = j.error.message || JSON.stringify(j.error); return; }
  const d = j.choices?.[0]?.delta || {};
  const m = document.querySelector('main');
  const follow = m.scrollHeight - m.scrollTop - m.clientHeight < 60;
  if (d.reasoning_content) {
    current.start ??= Date.now();
    current.think.hidden = false;
    current.thought.textContent += d.reasoning_content;
    current.label.textContent = '💡 Thinking…';
  }
  if (d.content) {
    endThought();
    current.text += d.content;
    current.box.hidden = false;
    current.box.innerHTML = render(current.text);
  }
  if (follow) m.scrollTop = m.scrollHeight;
};

function endThought() {
  if (current.start && !current.done) {
    current.done = true;
    current.label.textContent = `💡 Thought for ${((Date.now() - current.start) / 1000).toFixed(1)} s`;
  }
}

async function send() {
  if (busy) { stopChat(); return; }
  const typed = $('input').value.trim();
  if (!typed && !attached.length) return;
  const content = [typed, ...attached.map(f => `File: ${f.name}\n\`\`\`\n${f.text}\n\`\`\``)].filter(Boolean).join('\n\n');
  const time = new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
  const shown = [typed, ...attached.map(f => '📎 ' + f.name)].filter(Boolean).join('\n');
  add('user', `<div>${esc(shown)}</div><small>You · ${time}</small>`);
  $('input').value = ''; attached = []; $('files').textContent = '';

  const user = {role:'user', content};
  const messages = [...history, user];
  if ($('system').value.trim()) messages.unshift({role:'system', content:$('system').value.trim()});
  const body = {messages, stream:true};
  if ($('temp').value !== '') body.temperature = Number($('temp').value);
  if ($('max').value !== '') body.max_tokens = Number($('max').value);
  if ($('effort').value) body.reasoning_effort = $('effort').value;

  const el = add('bot', '<details hidden><summary></summary><div></div></details><div class="box" hidden></div>');
  const turn = current = {el, text:'', think:el.children[0], label:el.querySelector('summary'),
    thought:el.querySelector('details div'), box:el.children[1]};
  busy = true; $('send').textContent = '■';

  let res;
  try { res = await chat(JSON.stringify(body)); }
  catch (e) { res = {ok:false, error:String(e)}; }

  endThought();
  let error = turn.error;
  if (!res.ok && !res.aborted) {
    error = res.error || `HTTP ${res.status}`;
    try { error = JSON.parse(res.body).error.message || error; } catch {}
  }
  if (error) {
    turn.box.hidden = false;
    turn.box.insertAdjacentHTML('beforeend', `<div class="error">${esc(String(error))}</div>`);
  }
  // Keep only exchanges that produced an answer.
  if (turn.text) history.push(user, {role:'assistant', content:turn.text});
  current = null; busy = false; $('send').textContent = '➤';
}

async function poll() {
  const r = await api('GET', '/status', '');
  let s = {}; try { s = JSON.parse(r.body); } catch {}
  if (r.ok) {
    const h = await api('GET', '/health', '');
    loaded = !/unloaded/i.test((r.body || '') + (h.body || ''));
  }
  const state = !r.ok ? 'Offline' : busy ? 'Busy' : !loaded ? 'Unloaded' : String(s.state || s.status || 'Idle');
  $('status').textContent = '● ' + state[0].toUpperCase() + state.slice(1);
  $('load').textContent = loaded ? 'Unload' : 'Load';
  $('load').disabled = !r.ok || busy;
  if (!$('monitor').hidden) show('metrics', '/metrics');
  setTimeout(poll, 3000);
}

async function show(id, path) {
  const r = await api('GET', path, '');
  let t = r.error || r.body || `HTTP ${r.status}`;
  try { t = JSON.stringify(JSON.parse(r.body), null, 2); } catch {}
  $(id).textContent = t;
}

document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.tab').forEach(x => x.hidden = x.id !== b.dataset.tab);
  document.querySelector('footer').hidden = b.dataset.tab !== 'chatTab';
  if (b.dataset.tab === 'monitor') show('metrics', '/metrics');
  if (b.dataset.tab === 'about') show('props', '/props');
});
$('load').onclick = async () => {
  $('load').disabled = true;
  const r = await api('POST', loaded ? '/unload' : '/load', '{}');
  if (r.ok) $('note').textContent = 'Request accepted';
  else $('note').textContent = r.error || `Request failed: HTTP ${r.status}`;
};
$('theme').onclick = () => document.documentElement.classList.toggle('dark');
$('gear').onclick = () => $('settings').hidden = !$('settings').hidden;
$('send').onclick = send;
$('input').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) send(); }
};
$('fresh').onclick = () => { if (!busy) { history = []; $('chatTab').innerHTML = ''; } };
$('save').onclick = async () => {
  if (history.length) $('note').textContent = await saveChat(history.map(m => `## ${m.role}\n\n${m.content}`).join('\n\n'));
};
$('attach').onclick = () => $('picker').click();
$('picker').onchange = async e => {
  for (const f of e.target.files) {
    if (f.size > 200000) { $('note').textContent = f.name + ' is over 200 KB'; continue; }
    attached.push({name:f.name, text:await f.text()});
  }
  $('files').textContent = attached.map(f => '📎 ' + f.name).join('  ');
  e.target.value = '';
};
document.addEventListener('click', e => {
  if (!e.target.classList.contains('copy')) return;
  const t = document.createElement('textarea');
  t.value = e.target.closest('.code').querySelector('code').textContent;
  document.body.appendChild(t); t.select(); document.execCommand('copy'); t.remove();
});
poll();
</script>
</body></html>
)~~~";
