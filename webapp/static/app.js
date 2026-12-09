'use strict';
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmtMs = ms => ms == null ? '-' : ms < 10 ? ms.toFixed(1) : Math.round(ms).toLocaleString();

// Supports same-origin hosting and configured split frontends (window.ZEROP_API_BASE).
// Query-string ?api= overrides are restricted to same-origin, localhost, or explicit window.ZEROP_ALLOWED_API_ORIGINS
// so untrusted links cannot redirect requests or access tokens to an arbitrary host.
const API_BASE = (() => {
  const allowed = new Set(
    (Array.isArray(window.ZEROP_ALLOWED_API_ORIGINS) ? window.ZEROP_ALLOWED_API_ORIGINS : [])
      .map(u => { try { return new URL(String(u)).origin; } catch (e) { return ''; } })
      .filter(Boolean)
  );
  if (window.ZEROP_API_BASE) {
    try { allowed.add(new URL(String(window.ZEROP_API_BASE), location.origin).origin); } catch (e) {}
  }
  const qp = new URLSearchParams(location.search).get('api');
  if (qp) {
    try {
      const u = new URL(qp, location.origin);
      const isLocal = u.hostname === 'localhost' || u.hostname === '127.0.0.1';
      if ((u.protocol === 'https:' || (isLocal && u.protocol === 'http:')) &&
          (u.origin === location.origin || isLocal || allowed.has(u.origin))) {
        return u.href.replace(/\/+$/, '');
      }
    } catch (e) {}
  }
  if (window.ZEROP_API_BASE) return String(window.ZEROP_API_BASE).replace(/\/+$/, '');
  return '';
})();

const API_ORIGIN = (() => {
  try { return API_BASE ? new URL(API_BASE, location.origin).origin : location.origin; }
  catch (e) { return location.origin; }
})();
const TOKEN_KEY = 'zerop_token:' + API_ORIGIN;

// One-click presets: real RCSB PDB / AlphaFold DB IDs, fetched live and searched immediately.
const EXAMPLES = {
  search: [
    { label: 'LbuCas13a', sub: 'CRISPR ribonuclease', value: '5XWY' },
    { label: 'Cas13an13', sub: 'ancestral CRISPR ribonuclease (AlphaFold)', value: 'A0A7C5SD50' },
    { label: 'EsCas13d', sub: 'CRISPR ribonuclease', value: '6E9E' },
    { label: 'dCas9', sub: 'RNA-guided DNA endonuclease', value: '4OO8' },
    { label: 'Myoglobin', sub: 'classic all-α globin fold', value: '1MBA' },
  ],
  align: [
    { label: 'LbuCas13a vs Cas13an13', sub: 'PDB vs AlphaFold', a: '5XWY', b: 'A0A7C5SD50' },
    { label: 'Cas13an13 vs EsCas13d', sub: 'AlphaFold vs PDB', a: 'A0A7C5SD50', b: '6E9E' },
    { label: 'Myoglobin vs hemoglobin α', sub: 'two globin folds', a: '1MBA', b: '4HHB:A' },
  ],
};

const state = {
  mode: 'search',
  alpha: '0.10',
  slots: {},
  result: null,
  hits: [],
  sel: null,
  viewer: null,
  style: 'cartoon',
  hlAligned: true,
  spin: false,
  info: null,
  busy: false,
};

let token = '';
try { token = localStorage.getItem(TOKEN_KEY) || ''; } catch (e) { /* storage blocked */ }

async function api(path, body) {
  const opt = { method: body ? 'POST' : 'GET', headers: {} };
  const targetOrigin = new URL(API_BASE + path, location.origin).origin;
  if (token && targetOrigin === API_ORIGIN) opt.headers['X-Access-Token'] = token;
  if (body) opt.body = body;
  const r = await fetch(API_BASE + path, opt);
  const ct = r.headers.get('content-type') || '';
  const data = ct.includes('json') ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.detail) || r.statusText);
  return data;
}

function activeDb() {
  return ($('#db-select') && $('#db-select').value) || (state.info && state.info.default_db) || 'scope40';
}

function activeDbInfo() {
  if (!state.info || !state.info.databases) return null;
  const id = activeDb();
  return state.info.databases.find(d => d.id === id) || state.info.databases[0];
}

function hasDb(id) {
  return !!(state.info && (state.info.databases || []).some(d => d.id === id));
}

// Unified ID box. Mirrors classify_structure_id() in webapp/engine.py:
//   PDB:       5XWY, 5xwy, 6E9E:A, 6E9E_A, "6E9E A"
//   AlphaFold: A0A7C5SD50, P02185, AF-A0A7C5SD50-F1, AF-A0A7C5SD50-F1-model_v4
const PDB_RE = /^([0-9][A-Za-z0-9]{3})(?:(?:\s*[:_.]\s*|\s+)([A-Za-z0-9]{1,4}))?$/;
const UNIPROT = '(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})';
const AF_RE = new RegExp(`^(?:AF-)?(${UNIPROT})(?:-F(\\d+))?(?:-model_v\\d+)?(?:\\.(?:cif|pdb|bcif))?$`, 'i');

function parseStructureId(value) {
  const v = String(value || '').trim();
  let m = v.match(PDB_RE);
  if (m) return { kind: 'pdb', id: m[1].toUpperCase(), chain: m[2] || '', key: `pdb:${m[1].toUpperCase()}` };
  m = v.match(AF_RE);
  if (m) {
    const frag = m[2] && m[2] !== '1' ? `-F${m[2]}` : '';
    return { kind: 'afdb', id: m[1].toUpperCase(), chain: '', key: `afdb:${m[1].toUpperCase()}${frag}`, raw: frag ? `AF-${m[1].toUpperCase()}${frag}` : m[1].toUpperCase() };
  }
  return null;
}

function setDb(id) {
  if (!id || !hasDb(id) || activeDb() === id) return;
  $('#db-select').value = id;
  setMode(state.mode);
}

function setAlpha(a) {
  const ok = (state.info && state.info.conformal && state.info.conformal.alphas) || [0.1, 0.2];
  const v = ok.find(x => Math.abs(x - parseFloat(a)) < 1e-6);
  if (v == null) return;
  state.alpha = v.toFixed(2);
  $$('#alpha-seg button').forEach(b => {
    const on = b.dataset.alpha === state.alpha;
    b.classList.toggle('on', on); b.setAttribute('aria-checked', on);
  });
}

// ---------------------------------------------------------------- structure slots
function makeSlot(id, title) {
  const el = $('#' + id);
  el.replaceChildren($('#slot-tpl').content.cloneNode(true));
  $('.slot-title', el).textContent = title;
  const s = { el, src: 'id', file: null, chains: [], chainsFor: null, loadedKey: null, key: id, seq: 0 };
  state.slots[id] = s;
  const note = (t, kind) => {
    const n = $('.slot-note', el);
    n.textContent = t || '';
    n.classList.toggle('err', kind === true || kind === 'err');
    n.classList.toggle('ok', kind === 'ok');
  };
  s.note = note;

  const idIn = $('.struct-id', el);
  s.idValue = () => idIn.value;

  s.setSrc = src => {
    if (s.src === src) return;
    s.src = src;
    $$('.seg button', el).forEach(x => x.classList.toggle('on', x.dataset.src === src));
    $$('.src', el).forEach(x => x.hidden = !x.classList.contains('src-' + src));
    s.seq++; s.chains = []; s.chainsFor = null; s.loadedKey = null;
    $('.chain-row', el).hidden = true;
    note('');
    refreshRun();
  };
  // Switching tabs reloads whatever that tab already holds, so the Search button stays honest.
  $$('.seg button', el).forEach(b => b.onclick = () => {
    if (s.src === b.dataset.src) return;
    s.setSrc(b.dataset.src);
    if (b.dataset.src === 'id') {
      idIn.focus();
      const parsed = parseStructureId(idIn.value);
      if (parsed) fetchId(parsed);
    } else if (s.file) {
      const fd = new FormData(); fd.append('file', s.file);
      loadChains(s, fd, 'file', 'file:' + s.file.name);
    }
  });

  const drop = $('.drop', el), fileIn = $('input[type=file]', el);
  const setFile = async f => {
    if (!f) return;
    s.file = f;
    drop.classList.add('has');
    $('.drop-text', el).innerHTML = `<b>${esc(f.name)}</b> · ${(f.size / 1024).toFixed(0)} KB<br><small class="muted">click to replace</small>`;
    const fd = new FormData(); fd.append('file', f);
    await loadChains(s, fd, 'file', 'file:' + f.name);
  };
  fileIn.onchange = () => setFile(fileIn.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); setFile(e.dataTransfer.files[0]); };

  let idTimer;
  const fetchId = parsed => {
    const fd = new FormData();
    fd.append('structure_id', parsed.kind === 'pdb' ? parsed.id : (parsed.raw || parsed.id));
    if (parsed.chain) fd.append('chain', parsed.chain);
    return loadChains(s, fd, 'id', parsed.key, parsed);
  };
  idIn.oninput = () => {
    clearTimeout(idTimer);
    const parsed = parseStructureId(idIn.value);
    if (parsed && parsed.key === s.loadedKey && s.chainsFor === 'id') {
      // Same structure, maybe a different :chain suffix -> just switch chain locally.
      if (parsed.chain) {
        const hit = s.chains.find(c => c.id === parsed.chain) || s.chains.find(c => c.id.toLowerCase() === parsed.chain.toLowerCase());
        if (hit) $('.chain', el).value = hit.id;
      }
      refreshRun();
      return;
    }
    s.seq++; s.chains = []; s.chainsFor = null; s.loadedKey = null; $('.chain-row', el).hidden = true; refreshRun();
    const v = idIn.value.trim();
    if (!parsed) {
      note(v ? (v.length < 4 ? '' : 'Enter a 4-character PDB ID (5XWY, 6E9E:A) or a UniProt / AlphaFold accession (A0A7C5SD50, P02185)') : '');
      return;
    }
    note(`${parsed.kind === 'pdb' ? 'PDB ID' : 'AlphaFold / UniProt'} ${parsed.id} detected`);
    idTimer = setTimeout(() => fetchId(parsed), 350);
  };
  idIn.addEventListener('keydown', e => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    if (!$('#run').disabled) { run(); return; }
    // Enter before the debounce fired: fetch now, then run.
    const parsed = parseStructureId(idIn.value);
    if (!parsed || state.busy) return;
    clearTimeout(idTimer);
    fetchId(parsed).then(() => { if (slotReady(s) && !$('#run').disabled) run(); });
  });

  // Programmatic loader used by presets and share links. Resolves to true when the slot is ready.
  s.loadId = async value => {
    s.setSrc('id');
    clearTimeout(idTimer);
    idIn.value = value;
    const parsed = parseStructureId(value);
    if (!parsed) { note('Not a PDB or AlphaFold ID: ' + value, true); return false; }
    if (!(parsed.key === s.loadedKey && s.chainsFor === 'id')) await fetchId(parsed);
    else if (parsed.chain) {
      const hit = s.chains.find(c => c.id.toLowerCase() === parsed.chain.toLowerCase());
      if (hit) $('.chain', el).value = hit.id;
    }
    return slotReady(s);
  };
  $('.chain', el).onchange = () => {
    const c = s.chains.find(x => x.id === $('.chain', el).value);
    if (c) note(`${s.chains.length} protein chains · chain ${c.id}: ${c.n} residues`, 'ok');
  };
  return s;
}

async function loadChains(s, fd, src, key, parsed) {
  const my = ++s.seq;
  const where = src === 'file' ? '' : parsed && parsed.kind === 'pdb' ? 'RCSB PDB' : 'AlphaFold DB';
  s.note(src === 'file' ? 'Reading chains...' : `Fetching ${parsed ? parsed.id : ''} from ${where}...`);
  s.chains = []; s.chainsFor = null; s.loadedKey = null;
  refreshRun();
  try {
    const r = await api('/api/chains', fd);
    if (my !== s.seq) return;
    s.chains = r.chains; s.chainsFor = src; s.loadedKey = key;
    const sel = $('.chain', s.el);
    sel.innerHTML = r.chains.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${c.n} residues</option>`).join('');
    const selected = r.selected_chain && r.chains.some(c => c.id === r.selected_chain) ? r.selected_chain : (r.chains[0] && r.chains[0].id);
    if (selected) sel.value = selected;
    $('.chain-row', s.el).hidden = r.chains.length <= 1;
    const selectedMeta = r.chains.find(c => c.id === selected) || r.chains[0];
    const what = src === 'file' ? '' : `${r.label || (parsed ? parsed.id : '')} (${where}) · `;
    const msg = r.chains.length
      ? `${what}${r.chains.length} protein chain${r.chains.length > 1 ? 's' : ''} · chain ${selectedMeta.id}: ${selectedMeta.n} residues`
      : 'No protein chain found';
    s.note(msg, r.chains.length ? 'ok' : 'err');
  } catch (e) { if (my === s.seq) s.note(e.message, true); }
  refreshRun();
}

function slotReady(s) {
  if (!s.chains.length || s.chainsFor !== s.src) return false;
  if (s.src === 'file') return !!s.file;
  const parsed = parseStructureId(s.idValue());
  return !!parsed && parsed.key === s.loadedKey;
}

function appendSlot(fd, s, suffix) {
  const k = n => suffix ? `${n}_${suffix}` : n;
  let embeddedChain = '';
  if (s.src === 'file') fd.append(k('file'), s.file);
  else {
    const parsed = parseStructureId(s.idValue());
    fd.append(k('structure_id'), parsed ? (parsed.kind === 'pdb' ? parsed.id : (parsed.raw || parsed.id)) : s.idValue().trim());
    embeddedChain = parsed ? parsed.chain : '';
  }
  fd.append(k('chain'), $('.chain', s.el).value || embeddedChain || '');
}

function refreshRun() {
  const a = state.slots['slot-a'], b = state.slots['slot-b'];
  if (!a || !b) return;
  const ok = state.mode === 'search' ? slotReady(a) : slotReady(a) && slotReady(b);
  $('#run').disabled = !ok || state.busy;
  $$('.chip').forEach(c => c.disabled = state.busy);
}

function setMode(mode) {
  state.mode = mode;
  $$('.tab').forEach(t => { const on = t.dataset.mode === mode; t.classList.toggle('active', on); t.setAttribute('aria-selected', on); });
  $('#slot-b').hidden = mode !== 'align';
  $$('.opt-search').forEach(x => x.hidden = mode !== 'search');
  $('#db-label').hidden = mode !== 'search';
  $('.slot-title', $('#slot-a')).textContent = mode === 'search' ? 'Query structure' : 'Structure A (reference)';
  const dbi = activeDbInfo();
  $('#run-label').textContent = mode === 'search' ? `Search ${dbi ? dbi.label.split(' ')[0] : 'database'}` : 'Align';
  renderExamples();
  refreshRun();
}

// ---------------------------------------------------------------- examples
function renderExamples() {
  const list = EXAMPLES[state.mode] || [];
  $('#examples').hidden = !list.length;
  const tagOf = v => { const p = parseStructureId(v); return p && p.kind === 'afdb' ? 'afdb' : 'pdb'; };
  $('#example-chips').innerHTML = list.map((ex, i) => {
    const id = ex.value || `${ex.a} / ${ex.b}`;
    const cls = ex.value ? tagOf(ex.value) : (tagOf(ex.a) === tagOf(ex.b) ? tagOf(ex.a) : 'mixed');
    const action = state.mode === 'align' ? 'Fetch both structures and align' : `Fetch from ${cls === 'afdb' ? 'AlphaFold DB' : 'RCSB PDB'} and search`;
    const tip = `${ex.label} · ${id} — ${action}`;
    return `<button type="button" class="chip" data-i="${i}" title="${esc(tip)}"><span class="tag ${cls}">${esc(id)}</span><span class="chip-label">${esc(ex.label)}</span><small class="chip-sub">${esc(ex.sub || '')}</small></button>`;
  }).join('');
  $$('#example-chips .chip').forEach(c => c.onclick = () => runExample(list[+c.dataset.i]));
  refreshRun();
}

async function runExample(ex) {
  if (state.busy) return;
  const st = $('#status'); st.classList.remove('err');
  if (state.mode === 'align') {
    st.innerHTML = `<span class="spinner"></span>Fetching ${esc(ex.a)} and ${esc(ex.b)}...`;
    const [okA, okB] = await Promise.all([
      state.slots['slot-a'].loadId(ex.a),
      state.slots['slot-b'].loadId(ex.b),
    ]);
    if (okA && okB) run(); else if (!st.classList.contains('err')) st.textContent = '';
    return;
  }
  const p = parseStructureId(ex.value);
  st.innerHTML = `<span class="spinner"></span>Fetching ${esc(ex.value)} from ${p && p.kind === 'afdb' ? 'AlphaFold DB' : 'RCSB PDB'}...`;
  const ok = await state.slots['slot-a'].loadId(ex.value);
  if (ok) run();
  else if (!st.classList.contains('err')) st.textContent = '';
}

// ---------------------------------------------------------------- share links
function shareParams() {
  const s = state.slots['slot-a'];
  if (s.src !== 'id') return null;
  const parsed = parseStructureId(s.idValue());
  if (!parsed) return null;
  const p = new URLSearchParams();
  const keep = new URLSearchParams(location.search).get('api');
  if (keep) p.set('api', keep);
  p.set('id', parsed.kind === 'pdb' ? parsed.id : (parsed.raw || parsed.id));
  if (s.chains.length > 1) p.set('chain', $('.chain', s.el).value);
  p.set('db', activeDb());
  p.set('alpha', state.alpha);
  return p;
}

async function applyUrlQuery() {
  const p = new URLSearchParams(location.search);
  if (p.get('alpha')) setAlpha(p.get('alpha'));
  const value = (p.get('id') || p.get('pdb') || p.get('af') || '').trim().slice(0, 40);
  if (!value || !parseStructureId(value)) return;
  if (p.get('db')) setDb(p.get('db'));
  const s = state.slots['slot-a'];
  const ok = await s.loadId(value);
  const chain = p.get('chain');
  if (chain) {
    const hit = s.chains.find(c => c.id === chain) || s.chains.find(c => c.id.toLowerCase() === chain.toLowerCase());
    if (hit) $('.chain', s.el).value = hit.id;
  }
  if (ok) run();
}

// ---------------------------------------------------------------- run
async function run() {
  if (state.busy) return;
  state.busy = true; refreshRun();
  const st = $('#status'); st.classList.remove('err');
  const dbi = activeDbInfo();
  const label = state.mode === 'search'
    ? `Searching ${dbi ? dbi.n_domains.toLocaleString() + ' domains in ' + dbi.label.split(' ')[0] : activeDb()}`
    : 'Aligning';
  st.innerHTML = `<span class="spinner"></span>${esc(label)}...`;
  const t0 = performance.now();
  try {
    const fd = new FormData();
    if (state.mode === 'search') {
      appendSlot(fd, state.slots['slot-a']);
      fd.append('db', activeDb());
      fd.append('alpha', state.alpha);
      fd.append('mode', $('#score-mode').value);
      const r = await api('/api/search', fd);
      const rt = performance.now() - t0;
      showSearch(r, rt);
      const tm = r.timing_ms || {};
      const kern = tm.kernel != null ? tm.kernel : r.seconds * 1000;
      const parts = tm.kernel != null ? ` (Stage 1 ${fmtMs(tm.stage1)} ms · Stage 2 ${fmtMs(tm.stage2)} ms)` : '';
      const cp = r.conformal;
      const s1 = cp && cp.n_conformal != null ? ` Stage 1 admitted <b>${cp.n_conformal.toLocaleString()}</b> domains at the conformal cutoff.` : '';
      st.innerHTML = `Searched <b>${r.searched.toLocaleString()}</b> ${esc(r.db_label.split(' ')[0])} domains in <b>${fmtMs(kern)} ms</b>${parts}.${s1} ` +
        `<span class="muted">Server total ${fmtMs(tm.total)} ms · round trip ${fmtMs(rt)} ms.</span>`;
    } else {
      appendSlot(fd, state.slots['slot-a'], 'a');
      appendSlot(fd, state.slots['slot-b'], 'b');
      fd.append('mode', $('#score-mode').value);
      const r = await api('/api/align', fd);
      showPair(r);
      const ms = r.total_ms != null ? r.total_ms : r.seconds * 1000;
      st.innerHTML = `Aligned in <b>${fmtMs(ms)} ms</b>. <span class="muted">Round trip ${fmtMs(performance.now() - t0)} ms.</span>`;
    }
    revealResults();
  } catch (e) {
    st.textContent = e.message; st.classList.add('err');
  } finally {
    state.busy = false; refreshRun();
  }
}

function revealResults() {
  const el = $('#results');
  const top = el.getBoundingClientRect().top;
  if (top > window.innerHeight * 0.75) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---------------------------------------------------------------- search results
function pbar(v, cls) {
  if (v == null || !isFinite(v)) return '<span class="na">-</span>';
  const w = Math.max(0, Math.min(1, v)) * 100;
  return `<span class="pbar ${cls}"><span class="track"><span class="fill" style="width:${w.toFixed(1)}%"></span></span><span class="v">`;
}
const probCell = p => p == null ? '<span class="na">-</span>'
  : pbar(p, p >= 0.5 ? 'p-hi' : p >= 0.2 ? 'p-mid' : 'p-lo') + `${Math.round(p * 100)}%</span></span>`;
const tmCell = tm => tm == null ? '<span class="na">-</span>' : pbar(tm, 'tm' + (tm >= 0.5 ? ' hi' : '')) + `${tm.toFixed(2)}</span></span>`;

const SHIELD = '<svg class="shield" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.2l5.5 2v4.3c0 3.4-2.3 6-5.5 7.3C4.8 13.5 2.5 10.9 2.5 7.5V3.2z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M5.5 8.1l1.7 1.7 3.3-3.4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';

// Conformal guarantee badge + explanation of how the hit list was chosen.
function renderConformal(r) {
  const cp = r.conformal, wrap = $('#cp-wrap'), badge = $('#cp-badge'), note = $('#cp-note');
  note.hidden = true; note.className = 'cp-note'; badge.classList.remove('warn');
  if (!cp) {
    const total = r.n_hits_total;
    wrap.hidden = !total;
    if (total) badge.innerHTML = `${SHIELD}<span>Showing top <b>${r.hits.length}</b> of <b>${total.toLocaleString()}</b> hits returned by ${esc(r.db_label)}</span>`;
    return;
  }
  wrap.hidden = false;
  const a = Number(cp.alpha).toFixed(2), lvl = cp.level === 'Topology' ? 'topology' : 'fold';
  const pLab = cp.level === 'Topology' ? 'P(Topology)' : 'P(Fold)';
  const parts = [
    `<b>Conformal recall control (α = ${a})</b>`,
    cp.n_conformal != null ? `<b>${cp.n_conformal.toLocaleString()}</b> of ${r.searched.toLocaleString()} domains pass the Stage-1 cutoff λ = ${Number(cp.stage1_lambda).toFixed(3)}` : null,
    cp.n_confident != null ? `<b>${cp.n_confident.toLocaleString()}</b> hit${cp.n_confident === 1 ? '' : 's'} with ${pLab} ≥ ${Number(cp.p_min).toFixed(2)}` : null,
    cp.p_min != null ? 'Calibrated Venn–Abers probabilities' : null,
  ].filter(Boolean);
  badge.innerHTML = SHIELD + parts.map(x => `<span>${x}</span>`).join('<span class="sep">·</span>');
  badge.title = `Expected miss rate of true same-${lvl} relatives ≤ ${a} (held-out cFNR ${cp.heldout_cfnr}; ${cp.calibrated_on}${cp.transferred ? ' cutoff, transferred' : ''}). ${cp.reference}.`;
  let msg = '', warn = false;
  if (cp.selection === 'confident' && cp.n_confident > cp.n_shown) {
    msg = `Showing top ${cp.n_shown} of ${cp.n_confident.toLocaleString()} conformal hits with ${pLab} ≥ ${Number(cp.p_min).toFixed(2)}.`;
  } else if (cp.selection === 'conformal_top') {
    msg = `No high-confidence hits (${pLab} ≥ ${Number(cp.p_min).toFixed(2)}); showing the top ${cp.n_shown} conformal candidates.`; warn = true;
  } else if (cp.selection === 'uncalibrated') {
    msg = `Calibrated probabilities need 3D rescoring; showing the top ${cp.n_shown} conformal candidates by 0p score.`; warn = true;
  } else if (cp.selection === 'nearest') {
    msg = `No domain passed the conformal cutoff; showing the ${cp.n_shown} nearest Stage-1 candidates (not covered by the recall guarantee).`; warn = true;
  }
  if (cp.transferred) msg += (msg ? ' ' : '') + `The Stage-1 cutoff was calibrated on ${cp.calibrated_on} and transferred to this database.`;
  if (msg) { note.textContent = msg; note.hidden = false; if (!warn) note.classList.add('info'); }
  if (warn) badge.classList.add('warn');
}

function showSearch(r, rt) {
  state.result = r; state.searchDbKind = r.db_kind; state.hits = r.hits; state.query = r.query;
  $('#results').hidden = false; $('#results').classList.remove('single');
  const cath = r.db_kind === 'cath';
  $('#hits-title').textContent = `${r.hits.length} hit${r.hits.length === 1 ? '' : 's'} for ${r.query.label} (${r.query.L} aa)`;
  $('#hits-sub').textContent = `${r.db_label} · ${r.searched.toLocaleString()} domains · ${r.mode === '3d' ? '3D-rescored' : '1D SW'}` +
    (r.scoring_profile && r.scoring_profile.sva_applied ? ' · calibrated' : '');
  renderConformal(r);
  const tm = r.timing_ms || {};
  const kern = tm.kernel != null ? tm.kernel : r.seconds * 1000;
  const lat = $('#latency');
  lat.hidden = false;
  lat.textContent = `${fmtMs(kern)} ms`;
  lat.title = `Search kernel ${fmtMs(kern)} ms (Stage 1 ${fmtMs(tm.stage1)} ms, Stage 2 ${fmtMs(tm.stage2)} ms). Server total ${fmtMs(tm.total)} ms, round trip ${fmtMs(rt)} ms.`;
  $('#th-prob').textContent = cath ? 'P(Topology)' : 'P(Fold)';
  $('#th-prob2').textContent = cath ? 'P(Homology)' : 'P(Superfam)';
  $('#hits-card table').classList.toggle('no-prob', !r.hits.some(h => h.p_fold != null));
  $('#filter').value = '';
  state.sel = null;
  renderHits();
  if (r.hits.length) selectHit(r.hits[0]);
  else {
    $('#detail-title').textContent = 'No hits';
    $('#detail-desc').textContent = 'No database domain passed the conformal cutoff and Stage-2 alignment.';
    $('#metrics').innerHTML = ''; $('#aln').innerHTML = ''; $('#aln-overview').innerHTML = '';
  }
}

function renderHits() {
  const f = $('#filter').value.trim().toLowerCase();
  const rows = state.hits.filter(h => !f || [h.sid, h.sccs, h.fold, h.superfamily, h.family, h.protein, h.species, h.cl].join(' ').toLowerCase().includes(f));
  $('#hits').innerHTML = rows.length ? rows.map(h => {
    const tm = h.superposition ? h.superposition.tm_query : null;
    const sub = h.family ? [h.superfamily, h.fold].filter(Boolean).join(' · ') : (h.cl || '');
    const clsHtml = h.family || h.superfamily
      ? `<span class="fam-line" title="${esc(h.family || h.superfamily)}"><span class="sccs">${esc(h.sccs)}</span><span class="fam">${esc(h.family || h.superfamily)}</span></span><small title="${esc(sub)}">${esc(sub)}</small>`
      : `<span class="fam-line"><span class="sccs">${esc(h.sccs || '-')}</span></span><small title="${esc(sub)}">${esc(sub)}</small>`;
    const species = (h.species || '').replace(/\s*\[TaxId.*\]/, '');
    const prot = h.protein && h.protein !== h.sid ? h.protein : '';
    return `<tr data-sid="${esc(h.sid)}" class="${state.sel && state.sel.sid === h.sid ? 'sel' : ''}">
      <td class="num muted">${h.rank}${h.conformal_pass === false ? '<span class="cp-out" title="Below the conformal Stage-1 cutoff">†</span>' : ''}</td>
      <td class="dom"><span class="mono">${esc(h.sid)}</span>${prot ? `<small class="prot" title="${esc(prot)}">${esc(prot)}</small>` : ''}${species ? `<small title="${esc(species)}">${esc(species)}</small>` : ''}</td>
      <td class="cls col-cls">${clsHtml}</td>
      <td class="col-p1">${probCell(h.p_fold)}</td>
      <td class="col-p2">${probCell(h.p_sfam)}</td>
      <td class="num col-score">${h.score.toFixed(1)}</td>
      <td>${tmCell(tm)}</td>
      <td class="num col-lddt">${h.lddt.toFixed(2)}</td>
      <td class="num col-id">${Math.round(100 * h.identity)}</td>
      <td class="num col-aln" title="${h.aligned} aligned of ${h.L} target residues">${h.aligned}<span class="muted">/${h.L}</span></td></tr>`;
  }).join('') : `<tr><td colspan="10" class="empty">No hits match the filter.</td></tr>`;
  $$('#hits tr[data-sid]').forEach(tr => tr.onclick = () => selectHit(state.hits.find(h => h.sid === tr.dataset.sid)));
}

function externalLinks(h, dbKind) {
  const links = [];
  if (dbKind === 'scope') links.push(`<a href="https://scop.berkeley.edu/sid=${encodeURIComponent(h.sid)}" target="_blank" rel="noopener">SCOPe</a>`);
  if (dbKind === 'cath') links.push(`<a href="https://www.cathdb.info/version/latest/domain/${encodeURIComponent(h.sid)}" target="_blank" rel="noopener">CATH</a>`);
  if (dbKind === 'afdb') {
    const acc = h.sid.replace(/^AF-/, '').split('-')[0];
    links.push(`<a href="https://alphafold.ebi.ac.uk/entry/${encodeURIComponent(acc)}" target="_blank" rel="noopener">AlphaFold DB</a>`);
  }
  if (h.pdb && h.pdb.length === 4) {
    links.push(`<a href="https://www.rcsb.org/structure/${encodeURIComponent(h.pdb)}" target="_blank" rel="noopener">RCSB ${esc(h.pdb.toUpperCase())}</a>`);
  }
  return links.join(' · ');
}

async function selectHit(h) {
  if (!h) return;
  state.sel = h;
  const dbId = state.result.db;
  const dbKind = state.result.db_kind;
  $$('#hits tr').forEach(tr => tr.classList.toggle('sel', tr.dataset.sid === h.sid));
  $('#detail-title').textContent = `${state.query.label} ↔ ${h.sid}`;
  const lineage = [h.cl, h.fold, h.superfamily, h.family].filter(Boolean).join(' › ');
  const ext = externalLinks(h, dbKind);
  $('#detail-desc').innerHTML = `<b>${esc(h.protein)}</b>${h.species ? ' · ' + esc(h.species) : ''}<br><span class="muted">${esc(lineage)}</span>${ext ? ' · ' + ext : ''}`;
  const tpdb = await api(`/api/structure/${encodeURIComponent(dbId)}/${encodeURIComponent(h.sid)}`)
    .catch(e => { $('#status').textContent = e.message; return ''; });
  if (state.sel !== h) return;
  renderMetrics(h, state.query.L, h.L, false, dbKind);
  state.pair = { qLabel: state.query.label, tLabel: h.sid, qpdb: state.query.pdb, tpdb, res: h };
  draw(true);
}

// ---------------------------------------------------------------- pair result
function showPair(r) {
  state.result = r; state.sel = null;
  $('#results').hidden = false; $('#results').classList.add('single');
  $('#detail-title').textContent = `${r.query.label} ↔ ${r.target.label}`;
  $('#detail-desc').innerHTML = `<b>${esc(r.query.label)}</b>: ${r.query.L} residues · <b>${esc(r.target.label)}</b>: ${r.target.L} residues`;
  renderMetrics(r, r.query.L, r.target.L, true, null);
  state.pair = { qLabel: r.query.label, tLabel: r.target.label, qpdb: r.query.pdb, tpdb: r.target.pdb, res: r };
  draw(true);
}

function renderMetrics(h, qL, tL, pair, dbKind) {
  const s = h.superposition;
  const m = [];
  if (h.p_fold != null) {
    const flab = dbKind === 'cath' ? 'P(Topology)' : 'P(Fold)';
    const slab = dbKind === 'cath' ? 'P(Homology)' : 'P(Superfam)';
    m.push([flab, `${Math.round(h.p_fold * 100)}%`, 'Simplified Venn-Abers calibrated probability', 'prob']);
    m.push([slab, `${Math.round(h.p_sfam * 100)}%`, 'Simplified Venn-Abers calibrated probability', 'prob']);
  }
  m.push(
    ['0p score', h.score.toFixed(1), '(forward - reversed) SW score x sqrt(lDDT x TM)', 'key-m'],
    [pair ? 'TM (by A)' : 'TM (query)', s ? s.tm_query.toFixed(3) : '-', 'TM-score normalized by query length'],
    [pair ? 'TM (by B)' : 'TM (hit)', s ? s.tm_target.toFixed(3) : '-', 'TM-score normalized by target length'],
    ['lDDT', h.lddt.toFixed(3)],
    ['RMSD Å', s ? s.rmsd.toFixed(2) : '-', 'over all aligned pairs'],
    ['Core', s ? `${s.n_core}` : '-', 'aligned pairs within 5 Å after superposition'],
    ['Aligned', `${h.aligned}`, `of ${qL} / ${tL} residues`],
    ['Identity', `${Math.round(100 * h.identity)}%`],
  );
  $('#metrics').innerHTML = m.map(([k, v, t, c]) => `<div class="metric ${c || ''}" title="${esc(t || '')}"><b>${esc(v)}</b><span>${esc(k)}</span></div>`).join('');
}

// ---------------------------------------------------------------- 3D + alignment
function transformPdb(pdb, R, t) {
  return pdb.split('\n').map(l => {
    if (!l.startsWith('ATOM') && !l.startsWith('HETATM')) return l;
    const x = +l.slice(30, 38), y = +l.slice(38, 46), z = +l.slice(46, 54);
    const nx = R[0][0] * x + R[0][1] * y + R[0][2] * z + t[0];
    const ny = R[1][0] * x + R[1][1] * y + R[1][2] * z + t[1];
    const nz = R[2][0] * x + R[2][1] * y + R[2][2] * z + t[2];
    return l.slice(0, 30) + nx.toFixed(3).padStart(8) + ny.toFixed(3).padStart(8) + nz.toFixed(3).padStart(8) + l.slice(54);
  }).join('\n');
}

function pale(hex, f) {
  const n = parseInt(hex.replace('#', ''), 16), r = n >> 16, g = (n >> 8) & 255, b = n & 255;
  const m = 0xffffff;
  const mix = (a, c) => Math.round(a * (1 - f) + c * f);
  return '#' + [mix(r, m >> 16), mix(g, (m >> 8) & 255), mix(b, m & 255)].map(v => v.toString(16).padStart(2, '0')).join('');
}

function draw(refit) {
  const p = state.pair; if (!p) return;
  const r = p.res, sup = r.superposition;
  const tpdb = sup && p.tpdb ? transformPdb(p.tpdb, sup.R, sup.t) : p.tpdb;
  p.tpdbFit = tpdb;
  $('#lg-q').textContent = p.qLabel; $('#lg-t').textContent = p.tLabel;
  if (!window.$3Dmol) { $('#viewer').innerHTML = '<p class="empty">3D viewer did not load.</p>'; renderAln(); return; }
  if (!state.viewer) state.viewer = $3Dmol.createViewer($('#viewer'), { backgroundColor: 'white', antialias: true });
  const v = state.viewer;
  v.resize();
  const view = refit ? null : v.getView();
  v.removeAllModels(); v.removeAllLabels();
  const mq = v.addModel(p.qpdb, 'pdb'), mt = v.addModel(tpdb || '', 'pdb');
  const qa = r.path.map(x => x[0] + 1), ta = r.path.map(x => x[1] + 1);
  const qc = css('--q') || '#1b9e77', tc = css('--t') || '#d95f02';
  const hl = state.hlAligned && qa.length > 0;
  const fade = c => hl ? pale(c, .75) : c;
  if (state.style === 'trace') {
    const st = (c, w) => ({ cartoon: { style: 'trace', color: c, thickness: w } });
    mq.setStyle({}, st(fade(qc), hl ? 0.25 : 0.4)); mt.setStyle({}, st(fade(tc), hl ? 0.25 : 0.4));
    if (hl) { mq.setStyle({ resi: qa }, st(qc, 0.45)); mt.setStyle({ resi: ta }, st(tc, 0.45)); }
  } else {
    const st = c => ({ cartoon: { color: c, thickness: 0.5, arrows: true } });
    mq.setStyle({}, st(fade(qc))); mt.setStyle({}, st(fade(tc)));
    if (hl) { mq.setStyle({ resi: qa }, st(qc)); mt.setStyle({ resi: ta }, st(tc)); }
  }
  if (view) v.setView(view); else v.zoomTo();
  v.render();
  v.spin(state.spin ? 'y' : false);
  renderAln();
}

function renderAln() {
  const p = state.pair, r = p.res, a = r.aln, d = r.superposition ? r.superposition.dist : null;
  if (!a || !a.q) { $('#aln').innerHTML = '<p class="empty">No aligned region.</p>'; $('#aln-overview').innerHTML = ''; return; }
  const cols = [];
  let qi = a.q_start, ti = a.t_start, k = 0;
  for (let c = 0; c < a.q.length; c++) {
    const qg = a.q[c] === '-', tg = a.t[c] === '-';
    const col = { q: a.q[c], t: a.t[c], qi: qg ? null : qi, ti: tg ? null : ti, id: a.mid[c] === '|' };
    if (!qg && !tg) { col.k = k; col.dist = d ? d[k] : null; k++; }
    if (!qg) qi++;
    if (!tg) ti++;
    cols.push(col);
  }
  const cls = x => x == null ? '' : x < 2 ? 'd1' : x < 4 ? 'd2' : x < 8 ? 'd3' : 'd4';
  const W = 60, out = [];
  const short = s => s.length > 10 ? s.slice(0, 10) : s;
  for (let s = 0; s < cols.length; s += W) {
    const blk = cols.slice(s, s + W);
    const fq = blk.find(c => c.qi != null), ft = blk.find(c => c.ti != null);
    const row = (key, lab, first) => `<div><span class="lab ${key}" title="${esc(lab)}">${esc(short(lab))}</span><span class="pos">${String(first ? first[key + 'i'] + 1 : '').padStart(5)} </span>` +
      blk.map(c => `<span class="c ${c[key] === '-' ? 'gap' : c.id ? 'id' : ''}" data-k="${c.k ?? ''}" title="${c.k != null ? `${c.q}${c.qi + 1} ↔ ${c.t}${c.ti + 1}${c.dist != null ? ` · ${c.dist.toFixed(1)} Å` : ''}` : ''}">${esc(c[key])}</span>`).join('') + '</div>';
    const bar = `<div class="bar-row"><span class="lab"></span><span class="pos">${' '.repeat(6)}</span>` + blk.map(c => `<span class="c ${cls(c.dist)}"></span>`).join('') + '</div>';
    out.push(`<div class="blk" data-b="${s / W}">${row('q', p.qLabel, fq)}${bar}${row('t', p.tLabel, ft)}</div>`);
  }
  $('#aln').innerHTML = out.join('');
  $('#aln').scrollTop = 0;

  // Compact overview strip: one cell per alignment column, colored by post-superposition Cα distance.
  $('#aln-overview').innerHTML = cols.map(c => `<span class="${c.k == null ? 'gp' : cls(c.dist)}"></span>`).join('');
  $('#aln-overview').onclick = e => {
    const box = e.currentTarget.getBoundingClientRect();
    const col = Math.floor((e.clientX - box.left) / box.width * cols.length);
    const b = $(`#aln .blk[data-b="${Math.max(0, Math.floor(col / W))}"]`);
    if (!b) return;
    const aln = $('#aln');
    aln.scrollTop = b.offsetTop - aln.offsetTop;
    b.classList.remove('flash'); void b.offsetWidth; b.classList.add('flash');
  };

  $$('#aln .c[data-k]').forEach(el => {
    if (el.dataset.k === '') return;
    el.onmouseenter = () => {
      const k = +el.dataset.k, [i, j] = r.path[k];
      $$(`#aln .c[data-k="${k}"]`).forEach(x => x.classList.add('hov'));
      const v = state.viewer; if (!v) return;
      v.removeAllLabels();
      const m = v.getModel(0), n = v.getModel(1);
      const qa = m.selectedAtoms({ resi: i + 1, atom: 'CA' })[0], ta = n.selectedAtoms({ resi: j + 1, atom: 'CA' })[0];
      if (qa) v.addLabel(`${qa.resn}${i + 1}`, { position: qa, backgroundColor: css('--q'), fontColor: 'white', fontSize: 11, backgroundOpacity: .92, borderRadius: 4 });
      if (ta) v.addLabel(`${ta.resn}${j + 1}`, { position: ta, backgroundColor: css('--t'), fontColor: 'white', fontSize: 11, backgroundOpacity: .92, borderRadius: 4 });
      v.render();
    };
    el.onmouseleave = () => { $$('#aln .c.hov').forEach(x => x.classList.remove('hov')); if (state.viewer) { state.viewer.removeAllLabels(); state.viewer.render(); } };
  });
}

// ---------------------------------------------------------------- downloads
function download(name, text, type = 'text/plain') {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const safe = s => String(s).replace(/[^A-Za-z0-9._-]+/g, '_');

function hitExportRows() {
  const isCath = state.searchDbKind === 'cath';
  const head = isCath
    ? ['rank', 'sid', 'cath_code', 'class', 'architecture', 'topology', 'homology', 'protein', 'species', 'length', 'score', 'p_topology', 'p_homology', 'p_s35', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned', 'stage1_cos', 'conformal_pass']
    : ['rank', 'sid', 'sccs', 'class', 'fold', 'superfamily', 'family', 'protein', 'species', 'length', 'score', 'p_fold', 'p_sfam', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned', 'stage1_cos', 'conformal_pass'];
  const rows = state.hits.map(h => {
    const commonTail = [
      h.superposition ? h.superposition.tm_query.toFixed(4) : '',
      h.superposition ? h.superposition.tm_target.toFixed(4) : '',
      h.lddt, h.approx_tm,
      h.superposition ? h.superposition.rmsd.toFixed(3) : '',
      h.identity, h.aligned,
      h.stage1_cos ?? '', h.conformal_pass ?? '',
    ];
    if (isCath) {
      const parts = (h.sccs || '').split('.').filter(Boolean);
      const arch = parts.length >= 2 ? parts.slice(0, 2).join('.') : '';
      const topo = h.fold || (parts.length >= 3 ? parts.slice(0, 3).join('.') : '');
      const hom = h.superfamily || h.sccs || '';
      return [
        h.rank, h.sid, h.sccs, h.cl, arch, topo, hom, h.protein, h.species, h.L, h.score,
        h.p_fold ?? '', h.p_sfam ?? '', h.p_fam ?? '',
        ...commonTail,
      ];
    }
    return [
      h.rank, h.sid, h.sccs, h.cl, h.fold, h.superfamily, h.family, h.protein, h.species, h.L, h.score,
      h.p_fold ?? '', h.p_sfam ?? '',
      ...commonTail,
    ];
  });
  return { head, rows };
}

function setupDownloads() {
  $('#dl-hits-tsv').onclick = () => {
    const { head, rows } = hitExportRows();
    const cell = v => String(v ?? '').replace(/[\t\r\n]+/g, ' ');
    const text = [head.join('\t'), ...rows.map(r => r.map(cell).join('\t'))].join('\n');
    download(`0p_search_${safe(state.query.label)}.tsv`, text, 'text/tab-separated-values');
  };
  $('#dl-hits-json').onclick = () => {
    const { head, rows } = hitExportRows();
    const q = state.query || {};
    const r = state.result || {};
    const payload = {
      query: { id: q.id, kind: q.kind, label: q.label, chain: q.chain, length: q.L, sequence: q.seq },
      database: { id: r.db, label: r.db_label, kind: r.db_kind, searched: r.searched },
      conformal: r.conformal || null,
      mode: r.mode,
      scoring_profile: r.scoring_profile,
      timing_ms: r.timing_ms,
      hits: rows.map(row => Object.fromEntries(head.map((k, i) => [k, row[i]]))),
    };
    download(`0p_search_${safe(state.query.label)}.json`, JSON.stringify(payload, null, 2) + '\n', 'application/json');
  };
  $('#dl-pdb').onclick = () => {
    const p = state.pair; if (!p) return;
    const strip = s => (s || '').split('\n').filter(l => l.startsWith('ATOM')).join('\n');
    const text = `MODEL        1\n${strip(p.qpdb)}\nENDMDL\nMODEL        2\n${strip(p.tpdbFit || p.tpdb).replace(/^(ATOM.{17})A/gm, '$1B')}\nENDMDL\nEND\n`;
    download(`0p_${safe(p.qLabel)}_${safe(p.tLabel)}.pdb`, text);
  };
  $('#dl-fasta').onclick = () => {
    const p = state.pair; if (!p) return;
    const a = p.res.aln;
    download(`0p_${safe(p.qLabel)}_${safe(p.tLabel)}.fasta`, `>${p.qLabel} ${a.q_start + 1}-\n${a.q}\n>${p.tLabel} ${a.t_start + 1}-\n${a.t}\n`);
  };
  $('#share').onclick = async () => {
    const btn = $('#share');
    const p = shareParams();
    if (!p) { btn.textContent = 'Uploads cannot be shared'; setTimeout(() => btn.textContent = 'Share', 1800); return; }
    const url = `${location.origin}${location.pathname}?${p.toString()}`;
    try { await navigator.clipboard.writeText(url); btn.textContent = 'Link copied'; }
    catch (e) { window.prompt('Copy this link', url); }
    history.replaceState(null, '', url);
    setTimeout(() => btn.textContent = 'Share', 1800);
  };
}

// ---------------------------------------------------------------- viewer controls
function setupViewer() {
  $$('.view-btns [data-style]').forEach(b => b.onclick = () => {
    state.style = b.dataset.style;
    $$('.view-btns [data-style]').forEach(x => x.classList.toggle('on', x === b));
    draw(false);
  });
  $('#aligned-toggle').onclick = e => {
    state.hlAligned = !state.hlAligned;
    e.currentTarget.classList.toggle('on', state.hlAligned);
    draw(false);
  };
  $('#spin').onclick = e => {
    state.spin = !state.spin;
    e.currentTarget.classList.toggle('on', state.spin);
    if (state.viewer) state.viewer.spin(state.spin ? 'y' : false);
  };
  $('#reset-view').onclick = () => { if (state.viewer) { state.viewer.zoomTo(); state.viewer.render(); } };
  let rt;
  window.addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(() => { if (state.viewer) { state.viewer.resize(); state.viewer.render(); } }, 150);
  });
}

// ---------------------------------------------------------------- init
window.addEventListener('DOMContentLoaded', async () => {
  makeSlot('slot-a', 'Query structure');
  makeSlot('slot-b', 'Structure B (superposed onto A)');
  $$('.tab').forEach(t => t.onclick = () => setMode(t.dataset.mode));
  $('#db-select').onchange = () => setMode(state.mode);
  $('#run').onclick = run;
  $$('#alpha-seg button').forEach(b => b.onclick = () => setAlpha(b.dataset.alpha));
  $('#filter').oninput = renderHits;
  $('#how-link').onclick = () => { $('#how').open = true; };
  if (location.hash === '#how') $('#how').open = true;
  setupViewer();
  setupDownloads();
  renderExamples();

  const tokIn = $('#token');
  tokIn.value = token;
  tokIn.oninput = () => {
    token = tokIn.value.trim();
    try { localStorage.setItem(TOKEN_KEY, token); } catch (e) {}
  };

  try {
    state.info = await api('/api/info');
    document.body.classList.toggle('auth-required', !!state.info.auth);
    const dbs = state.info.databases || [];
    $('#db-select').innerHTML = dbs.map(d =>
      `<option value="${esc(d.id)}"${d.id === state.info.default_db ? ' selected' : ''}>${esc(d.label)}</option>`
    ).join('');
    if (!state.info.has_tmalign) {
      $('#score-mode').value = '1d';
      $('#score-mode option[value="3d"]').disabled = true;
    }
    const total = dbs.reduce((a, d) => a + (d.n_domains || 0), 0);
    if (total) {
      $('#stat-domains').textContent = total >= 1000 ? `${(total / 1000).toFixed(total >= 10000 ? 0 : 1)}k` : String(total);
      $('#stat-domains').nextElementSibling.textContent = `${dbs.map(d => d.label.split(' ')[0]).join(' + ')} domains`;
    }
    const dbSummary = dbs.map(d => `${d.label}: ${(d.n_domains || 0).toLocaleString()}`).join(' · ');
    $('#assets-line').textContent = `Engine: ${state.info.engine} · ${state.info.threads} threads · ${dbSummary} · Rate limit: ${state.info.rate_limit_rpm} req/min/IP`;
    setMode('search');
    if (!state.info.auth || token) applyUrlQuery();
  } catch (e) {
    $('#status').textContent = `Could not reach 0p API${API_BASE ? ' (' + API_BASE + ')' : ''}: ${e.message}`;
    $('#status').classList.add('err');
  }
});
