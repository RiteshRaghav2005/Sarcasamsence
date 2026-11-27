/* SarcasmSense AI - front end. Plain JS, no libraries, works fully offline. */
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let current = null, typing = null;

async function api(path, body) {
  const opt = body !== undefined ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {};
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || 'Request failed');
  return j;
}
function toast(msg) {
  const t = $('toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove('show'), 2600);
}

/* ---------- tabs ---------- */
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('show', p.id === 'tab-' + b.dataset.tab));
  if (b.dataset.tab === 'history') loadHistory();
}));

/* ---------- status ---------- */
async function loadStatus() { /* status pill removed from UI */ }

/* ---------- examples ---------- */
const EXAMPLES = [
  'Oh great, another Monday morning meeting.',
  'I love this new phone, the camera is amazing.',
  'Yeah right, like that will ever work \uD83D\uDE44',
  'Thanks a lot for deleting my file, really helpful.',
  'The train leaves at 7:45 from platform three.',
  'Wah bhai, phir se late, kya baat hai.',
  "I'm so happy today, my team won the match!"
];
$('examples').innerHTML = EXAMPLES.map(t => `<button class="chip">${esc(t)}</button>`).join('');
$('examples').addEventListener('click', e => {
  if (e.target.classList.contains('chip')) { $('input').value = e.target.textContent; updateCount(); analyze(); }
});
function updateCount() { $('count').textContent = `${$('input').value.length} / 1500`; }
$('input').addEventListener('input', updateCount);
$('input').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) analyze(); });
$('clearBtn').addEventListener('click', () => { $('input').value = ''; updateCount(); $('result').hidden = true; $('emptyCard').hidden = false; });
$('goBtn').addEventListener('click', analyze);

/* ---------- analyze ---------- */
async function analyze() {
  const text = $('input').value.trim();
  if (!text) { toast('Please type something first.'); return; }
  const btn = $('goBtn'); btn.disabled = true; btn.textContent = 'Analyzing...';
  try { render(await api('/api/analyze', {text})); loadStatus(); }
  catch (e) { toast(e.message); }
  finally { btn.disabled = false; btn.textContent = 'Analyze'; }
}

function render(r) {
  current = r;
  $('emptyCard').hidden = true; $('result').hidden = false;

  const yes = r.label === 1;
  const v = $('verdict'); v.textContent = r.verdict; v.className = 'badge ' + (yes ? 'yes' : 'no');
  $('conf').textContent = r.confidence;
  $('topEmo').textContent = r.emotion.top;
  $('emoSrc').textContent = '(' + r.emotion.source + ')';
  gauge(r.score, yes);

  $('hl').innerHTML = r.highlights.length
    ? r.highlights.map(h => h.weight > 0 ? `<mark style="--w:${h.weight}">${esc(h.word)}</mark>` : esc(h.word)).join(' ')
    : esc(r.text);

  typewriter($('explain'), r.explanation);

  const chips = [];
  r.pos_words.length && chips.push(`cheerful words: ${r.pos_words.join(', ')}`);
  r.ctx_words.length && chips.push(`negative situation: ${r.ctx_words.join(', ')}`);
  r.cues.forEach(c => chips.push(`cue: ${c.match}`));
  $('cues').innerHTML = chips.map(c => `<span class="chip cue">${esc(c)}</span>`).join('');

  radar(r.emotion.probs, r.emotion.top);
  bars(r.signals);

  $('nbrs').innerHTML = r.neighbors.length ? r.neighbors.map(n =>
    `<li><span class="tag ${n.label ? 's' : 'n'}">${n.label ? 'SARCASTIC' : 'GENUINE'}</span><span>${esc(n.text)}</span><small>${Math.round(n.sim * 100)}% similar</small></li>`
  ).join('') : '<li class="muted">No close matches in the knowledge base.</li>';

}

function gauge(score, yes) {
  const R = 54, C = 2 * Math.PI * R, col = yes ? '#db2777' : '#0891b2';
  $('gauge').innerHTML =
    `<circle cx="70" cy="70" r="${R}" fill="none" stroke="#eceef5" stroke-width="11"/>` +
    `<circle id="gArc" cx="70" cy="70" r="${R}" fill="none" stroke="${col}" stroke-width="11" stroke-linecap="round" ` +
    `stroke-dasharray="0 ${C}" style="transition:stroke-dasharray 1s cubic-bezier(.2,.8,.2,1);"/>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $('gArc').setAttribute('stroke-dasharray', `${C * score / 100} ${C}`);
  }));
  const el = $('gScore'), t0 = performance.now();
  (function step(t) {
    const k = Math.min(1, (t - t0) / 900);
    el.textContent = Math.round(score * k);
    if (k < 1) requestAnimationFrame(step); else el.textContent = Math.round(score);
  })(t0);
}

function typewriter(el, text) {
  clearInterval(typing); el.textContent = ''; let i = 0;
  typing = setInterval(() => { i += 3; el.textContent = text.slice(0, i); if (i >= text.length) clearInterval(typing); }, 12);
}

function radar(probs, top) {
  const order = ['anger','disgust','fear','joy','neutral','sadness','surprise'];
  const cx = 150, cy = 118, R = 74, n = order.length;
  const max = Math.max(0.35, ...order.map(k => probs[k]));
  const pt = (i, v, rr = R) => { const a = -Math.PI / 2 + i * 2 * Math.PI / n; return [cx + Math.cos(a) * rr * v, cy + Math.sin(a) * rr * v]; };
  let s = '';
  [0.25, 0.5, 0.75, 1].forEach(g => {
    s += `<polygon points="${order.map((_, i) => pt(i, g).join(',')).join(' ')}" fill="none" stroke="#e3e6ef"/>`;
  });
  order.forEach((_, i) => { const [x, y] = pt(i, 1); s += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#e3e6ef"/>`; });
  const sc = k => Math.sqrt(probs[k] / max);
  const poly = order.map((k, i) => pt(i, sc(k)).join(',')).join(' ');
  s += `<polygon points="${poly}" fill="rgba(124,58,237,.22)" stroke="#7c3aed" stroke-width="2" stroke-linejoin="round"/>`;
  order.forEach((k, i) => {
    const [dx, dy] = pt(i, sc(k));
    s += `<circle cx="${dx}" cy="${dy}" r="3" fill="${k === top ? '#db2777' : '#0891b2'}"/>`;
    const a = -Math.PI / 2 + i * 2 * Math.PI / n, lx = cx + Math.cos(a) * (R + 14), ly = cy + Math.sin(a) * (R + 14);
    const anc = Math.cos(a) > 0.3 ? 'start' : Math.cos(a) < -0.3 ? 'end' : 'middle';
    s += `<text x="${lx}" y="${ly + 4}" text-anchor="${anc}" font-size="11" fill="${k === top ? '#be185d' : '#6b7280'}" font-weight="${k === top ? 700 : 400}">${k} ${Math.round(probs[k] * 100)}%</text>`;
  });
  $('radar').innerHTML = s;
}

function bars(sg) {
  const rows = [
    ['Text model says sarcastic', sg.text_model, ''],
    ['Cheerful wording', sg.cheerful_wording, ''],
    ['Negative situation', sg.negative_situation, 'neg'],
    ['Tone vs situation mismatch', sg.mismatch, 'pink'],
    ['Sarcasm cue phrases', sg.cue_strength, 'pink'],
    ['Similar examples vote sarcastic', sg.similar_vote, '']
  ];
  $('bars').innerHTML = rows.map(([l, v, c]) =>
    `<div class="bar"><div class="lbl"><span>${l}</span><span>${Math.round(v * 100)}%</span></div><div class="track"><div class="fill ${c}" data-w="${v * 100}"></div></div></div>`).join('');
  requestAnimationFrame(() => requestAnimationFrame(() => document.querySelectorAll('#bars .fill').forEach(f => f.style.width = f.dataset.w + '%')));
}

/* ---------- feedback ---------- */
async function sendFeedback(label) {
  if (!current) return;
  try {
    const r = await api('/api/feedback', {text: current.text, label});
    toast(`Saved. ${r.pending} correction(s) waiting - it will be used the next time the model is retrained.`); loadStatus();
  } catch (e) { toast(e.message); }
}
$('fbOk').addEventListener('click', () => current && sendFeedback(current.label));
$('fbBad').addEventListener('click', () => current && sendFeedback(1 - current.label));

/* ---------- batch ---------- */
function parseCSV(text) {
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(cur); cur = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cur); rows.push(row); row = []; cur = ''; }
    else cur += c;
  }
  if (cur || row.length) { row.push(cur); rows.push(row); }
  return rows;
}
$('batchFile').addEventListener('change', e => {
  const f = e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    let lines;
    if (f.name.toLowerCase().endsWith('.csv')) {
      const rows = parseCSV(String(rd.result)).filter(r => r.length && r.join('').trim());
      let col = 0, start = 0;
      if (rows.length) {
        const h = rows[0].map(x => x.trim().toLowerCase()).indexOf('text');
        if (h >= 0) { col = h; start = 1; }
      }
      lines = rows.slice(start).map(r => (r[col] || '').replace(/\s+/g, ' ').trim());
    } else lines = String(rd.result).split(/\r?\n/);
    $('batchInput').value = lines.filter(Boolean).join('\n');
    toast(`Loaded ${lines.filter(Boolean).length} lines`);
  };
  rd.readAsText(f);
});
let batchRows = [];
$('batchGo').addEventListener('click', async () => {
  const texts = $('batchInput').value.split('\n').map(s => s.trim()).filter(Boolean);
  if (!texts.length) { toast('Add some lines first.'); return; }
  const b = $('batchGo'); b.disabled = true; b.textContent = 'Running...';
  try {
    batchRows = (await api('/api/batch', {texts})).results;
    const s = batchRows.filter(r => r.verdict === 'Sarcastic').length;
    $('batchSummary').textContent = `${batchRows.length} messages \u00b7 ${Math.round(100 * s / batchRows.length)}% sarcastic`;
    $('batchTable').innerHTML = '<tr><th>#</th><th>Message</th><th>Verdict</th><th>Score</th><th>Emotion</th></tr>' +
      batchRows.map((r, i) => `<tr><td>${i + 1}</td><td>${esc(r.text)}</td><td class="${r.verdict === 'Sarcastic' ? 'v-s' : 'v-n'}">${r.verdict}</td><td>${r.score}%</td><td>${r.emotion}</td></tr>`).join('');
    $('batchOut').hidden = false;
  } catch (e) { toast(e.message); }
  finally { b.disabled = false; b.textContent = 'Run batch'; }
});
$('batchDl').addEventListener('click', () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const csv = 'text,verdict,score,emotion,confidence\n' + batchRows.map(r => [q(r.text), r.verdict, r.score, r.emotion, r.confidence].join(',')).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv'})); a.download = 'sarcasm_results.csv'; a.click();
});

/* ---------- history ---------- */
async function loadHistory() {
  const rows = (await api('/api/history')).rows;
  $('histTable').innerHTML = '<tr><th>Time</th><th>Message</th><th>Verdict</th><th>Score</th><th>Emotion</th></tr>' +
    (rows.length ? rows.map(r => `<tr><td>${new Date(r.ts * 1000).toLocaleString()}</td><td>${esc(r.text)}</td><td class="${r.verdict === 'Sarcastic' ? 'v-s' : 'v-n'}">${r.verdict}</td><td>${r.score}%</td><td>${r.emotion}</td></tr>`).join('')
      : '<tr><td colspan="5" class="muted">Nothing yet. Analyze something first.</td></tr>');
}
$('histClear').addEventListener('click', async () => { await api('/api/history/clear', {}); loadHistory(); });

/* ---------- voice input (speech to text) ---------- */
(function () {
  const btn = $('micBtn'), bar = $('micBar'), status = $('micStatus'), lang = $('micLang');
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { btn.hidden = true; bar.hidden = true; return; }   // browser has no speech support
  let rec = null, listening = false, base = '';
  const MAX = 1500;

  function setUI(on) {
    listening = on;
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-label', on ? 'Stop voice input' : 'Start voice input');
    status.hidden = !on;
  }
  function stop() { if (rec) rec.stop(); }
  function start() {
    rec = new SR();
    rec.lang = lang.value;
    rec.continuous = true;
    rec.interimResults = true;
    base = $('input').value;
    if (base && !/\s$/.test(base)) base += ' ';
    rec.onstart = () => setUI(true);
    rec.onresult = e => {
      let fin = '', interim = '';
      for (let i = 0; i < e.results.length; i++) {
        (e.results[i].isFinal ? (fin += e.results[i][0].transcript) : (interim += e.results[i][0].transcript));
      }
      $('input').value = (base + fin + interim).slice(0, MAX);
      updateCount();
    };
    rec.onerror = e => {
      const msg = {
        'not-allowed': 'Microphone blocked. Allow mic access in the browser address bar.',
        'service-not-allowed': 'Microphone blocked. Allow mic access in the browser address bar.',
        'audio-capture': 'No microphone found.',
        'network': 'Voice input needs an internet connection in this browser.',
        'language-not-supported': 'This language is not supported for voice input.'
      }[e.error];
      if (msg) toast(msg);
    };
    rec.onend = () => { setUI(false); $('input').value = $('input').value.trim(); updateCount(); };
    try { rec.start(); } catch (_) { /* already started */ }
  }
  btn.addEventListener('click', () => listening ? stop() : start());
  lang.addEventListener('change', () => { if (listening) { stop(); setTimeout(start, 250); } });
  $('clearBtn').addEventListener('click', stop);
  $('goBtn').addEventListener('click', stop);
})();

loadStatus();
