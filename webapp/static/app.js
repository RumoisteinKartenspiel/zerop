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

// One-click examples. Gallery IDs were checked against the SCOPe40 / CATH S40 stores;
// PDB / AlphaFold examples are fetched live from RCSB / AFDB.
const EXAMPLES = {
  search: [
    { label: 'Ancestral Cas13an13', sub: 'microbial ribonuclease', src: 'afdb', value: 'A0A7C5SD50', tag: 'AFDB' },
    { label: 'EsCas13d', sub: 'CRISPR RNA-guided RNase', src: 'pdb', value: '6E9E', tag: 'PDB' },
    { label: 'Myoglobin', sub: 'all-α globin fold', src: 'gallery', value: 'd1mbaa_', db: 'scope40', tag: 'SCOPe' },
    { label: 'Hemoglobin', sub: 'CATH globin fold', src: 'gallery', value: '1a00B00', db: 'cath_s40', tag: 'CATH' },
    { label: 'TIM barrel', sub: 'triose-phosphate isomerase', src: 'gallery', value: 'd1w0ma_', db: 'scope40', tag: 'SCOPe' },
    { label: 'GFP', sub: 'green fluorescent protein', src: 'pdb', value: '1EMA', tag: 'PDB' },
    { label: 'Immunoglobulin', sub: 'human antibody constant domain', src: 'gallery', value: 'd1dn0b2', db: 'scope40', tag: 'SCOPe' },
  ],
  align: [
    { label: 'Cas13an13 vs EsCas13d', sub: 'AlphaFold vs PDB', a: { src: 'afdb', value: 'A0A7C5SD50' }, b: { src: 'pdb', value: '6E9E' }, tag: 'AF+PDB' },
    { label: 'Myoglobin vs trematode globin', sub: 'two globin folds', a: { src: 'gallery', value: 'd1mbaa_' }, b: { src: 'gallery', value: 'd1h97a_' }, db: 'scope40', tag: 'SCOPe' },
    { label: 'Two TIM barrels', sub: 'cross-species isomerases', a: { src: 'gallery', value: 'd1w0ma_' }, b: { src: 'gallery', value: 'd2vxna_' }, db: 'scope40', tag: 'SCOPe' },
    { label: 'GFP vs coral fluoroprotein', sub: 'fluorescent β-barrels', a: { src: 'gallery', value: 'd2wura_' }, b: { src: 'gallery', value: 'd3neda_' }, db: 'scope40', tag: 'SCOPe' },
  ],
};

const state = {
  mode: 'search',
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

function parsePdbInput(value) {
  const m = String(value || '').trim().match(/^([A-Za-z0-9]{4})(?:[:_]([A-Za-z0-9]{1,2}))?$/);
  if (!m) return null;
  return { id: m[1].toUpperCase(), chain: m[2] || '' };
}

function autocompleteDesc(it) {
  const parts = [];
  const add = v => {
    if (v && !parts.some(x => x.toLowerCase() === String(v).toLowerCase())) parts.push(v);
  };
  if (it.protein && !/^CATH\s/.test(it.protein)) add(it.protein);
  else add(it.cl);
  add(it.family);
  add(it.fold);
  add(it.superfamily);
  return parts.filter(Boolean).slice(0, 3).join(' · ') || it.protein || it.sid;
}

function setDb(id) {
  if (!id || !hasDb(id) || activeDb() === id) return;
  $('#db-select').value = id;
  setMode(state.mode);
}

// ---------------------------------------------------------------- structure slots
function makeSlot(id, title) {
  const el = $('#' + id);
  el.replaceChildren($('#slot-tpl').content.cloneNode(true));
  $('.slot-title', el).textContent = title;
  const s = { el, src: 'file', file: null, chains: [], key: id, seq: 0 };
  state.slots[id] = s;
  const note = (t, kind) => {
    const n = $('.slot-note', el);
    n.textContent = t || '';
    n.classList.toggle('err', kind === true || kind === 'err');
    n.classList.toggle('ok', kind === 'ok');
  };
  s.note = note;

  s.setSrc = src => {
    s.src = src;
    $$('.seg button', el).forEach(x => x.classList.toggle('on', x.dataset.src === src));
    $$('.src', el).forEach(x => x.hidden = !x.classList.contains('src-' + src));
    $('.chain-row', el).hidden = src === 'gallery' || s.chains.length <= 1 || s.chainsFor !== src;
    note('');
    refreshRun();
  };
  $$('.seg button', el).forEach(b => b.onclick = () => {
    s.setSrc(b.dataset.src);
    const inp = $('.src-' + b.dataset.src + ' input', el);
    if (inp && inp.type !== 'file') inp.focus();
  });

  const drop = $('.drop', el), fileIn = $('input[type=file]', el);
  const setFile = async f => {
    if (!f) return;
    s.file = f;
    drop.classList.add('has');
    $('.drop-text', el).innerHTML = `<b>${esc(f.name)}</b> · ${(f.size / 1024).toFixed(0)} KB<br><small class="muted">click to replace</small>`;
    const fd = new FormData(); fd.append('file', f);
    await loadChains(s, fd, 'file');
  };
  fileIn.onchange = () => setFile(fileIn.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); setFile(e.dataTransfer.files[0]); };

  const pdbIn = $('.pdb-id', el);
  let pdbTimer;
  pdbIn.oninput = () => {
    clearTimeout(pdbTimer); s.seq++; s.chains = []; $('.chain-row', el).hidden = true; refreshRun();
    const v = pdbIn.value.trim();
    const parsed = parsePdbInput(v);
    if (!parsed) { note(v ? 'Use a 4-character PDB ID, optionally with :A or _A for a chain' : ''); return; }
    pdbTimer = setTimeout(() => {
      const fd = new FormData(); fd.append('pdb_id', parsed.id);
      if (parsed.chain) fd.append('chain', parsed.chain);
      loadChains(s, fd, 'pdb');
    }, 300);
  };

  const afIn = $('.af-id', el);
  let afTimer;
  afIn.oninput = () => {
    clearTimeout(afTimer); s.seq++; s.chains = []; $('.chain-row', el).hidden = true; refreshRun();
    const v = afIn.value.trim();
    if (v.length < 6) { note(v ? 'Enter a UniProt accession (e.g. P00533, A0A7C5SD50)' : ''); return; }
    afTimer = setTimeout(() => { const fd = new FormData(); fd.append('af_id', v); loadChains(s, fd, 'afdb'); }, 400);
  };

  // Programmatic loaders used by example chips and share links. Resolve to true when the slot is ready.
  s.loadId = async (src, value) => {
    s.setSrc(src);
    if (src === 'gallery') { $('.sid', el).value = value; note(''); refreshRun(); return slotReady(s); }
    const inp = src === 'pdb' ? pdbIn : afIn;
    clearTimeout(pdbTimer); clearTimeout(afTimer);
    inp.value = value;
    const fd = new FormData();
    if (src === 'pdb') {
      const parsed = parsePdbInput(value);
      fd.append('pdb_id', parsed ? parsed.id : value);
      if (parsed && parsed.chain) fd.append('chain', parsed.chain);
    } else {
      fd.append('af_id', value);
    }
    await loadChains(s, fd, src);
    return slotReady(s);
  };

  const sidIn = $('.sid', el), list = $('.ac-list', el);
  let acTimer, acItems = [], acHl = -1;
  const pick = it => {
    sidIn.value = it.sid;
    list.hidden = true;
    note(`${it.sccs ? it.sccs + ' · ' : ''}${autocompleteDesc(it)} · ${it.L} residues`, 'ok');
    refreshRun();
  };
  sidIn.oninput = () => {
    clearTimeout(acTimer); refreshRun(); note('');
    const q = sidIn.value.trim();
    if (q.length < 2) { list.hidden = true; return; }
    acTimer = setTimeout(async () => {
      const dbAtQuery = activeDb();
      let items;
      try {
        items = await api('/api/domains?db=' + encodeURIComponent(dbAtQuery) + '&q=' + encodeURIComponent(q));
      } catch (e) { note(e.message, true); return; }
      if (sidIn.value.trim() !== q || activeDb() !== dbAtQuery) return;
      acItems = items;
      acHl = -1;
      list.innerHTML = acItems.map((it, i) =>
        `<li data-i="${i}"><span class="mono">${esc(it.sid)}</span><small>${esc(it.sccs ? it.sccs + ' · ' : '')}${esc(autocompleteDesc(it))} · ${esc(it.L)} aa</small></li>`
      ).join('');
      list.hidden = !acItems.length;
      if (!acItems.length) note(`No ${activeDbInfo() ? activeDbInfo().label : 'gallery'} domains match "${q}"`);
      $$('li', list).forEach(li => li.onmousedown = e => { e.preventDefault(); pick(acItems[+li.dataset.i]); });
    }, 150);
  };
  sidIn.onkeydown = e => {
    if (e.key === 'Enter' && list.hidden) { if (!$('#run').disabled) run(); return; }
    if (list.hidden) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); acHl = (acHl + (e.key === 'ArrowDown' ? 1 : -1) + acItems.length) % acItems.length;
      $$('li', list).forEach((li, i) => li.classList.toggle('hl', i === acHl));
    } else if (e.key === 'Enter' && acHl >= 0) { e.preventDefault(); pick(acItems[acHl]); }
    else if (e.key === 'Escape') list.hidden = true;
  };
  sidIn.onblur = () => setTimeout(() => list.hidden = true, 100);
  [pdbIn, afIn].forEach(inp => inp.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !$('#run').disabled) run();
  }));
  return s;
}

async function loadChains(s, fd, src) {
  const my = ++s.seq;
  s.note(src === 'file' ? 'Reading chains...' : `Fetching from ${src === 'pdb' ? 'RCSB PDB' : 'AlphaFold DB'}...`);
  s.chains = [];
  refreshRun();
  try {
    const r = await api('/api/chains', fd);
    if (my !== s.seq) return;
    s.chains = r.chains; s.chainsFor = src;
    const sel = $('.chain', s.el);
    sel.innerHTML = r.chains.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${c.n} residues</option>`).join('');
    const selected = r.selected_chain && r.chains.some(c => c.id === r.selected_chain) ? r.selected_chain : (r.chains[0] && r.chains[0].id);
    if (selected) sel.value = selected;
    $('.chain-row', s.el).hidden = r.chains.length <= 1;
    const selectedMeta = r.chains.find(c => c.id === selected) || r.chains[0];
    s.note(r.chains.length
      ? `${r.chains.length} protein chain${r.chains.length > 1 ? 's' : ''} · chain ${selectedMeta.id}: ${selectedMeta.n} residues`
      : 'No protein chain found', r.chains.length ? 'ok' : 'err');
  } catch (e) { if (my === s.seq) s.note(e.message, true); }
  refreshRun();
}

function slotReady(s) {
  if (s.src === 'file') return !!s.file && s.chains.length > 0 && s.chainsFor === 'file';
  if (s.src === 'pdb') return !!parsePdbInput($('.pdb-id', s.el).value) && s.chains.length > 0 && s.chainsFor === 'pdb';
  if (s.src === 'afdb') return $('.af-id', s.el).value.trim().length >= 6 && s.chains.length > 0 && s.chainsFor === 'afdb';
  return $('.sid', s.el).value.trim().length >= 4;
}

function appendSlot(fd, s, suffix) {
  const k = n => suffix ? `${n}_${suffix}` : n;
  let embeddedChain = '';
  if (s.src === 'file') fd.append(k('file'), s.file);
  if (s.src === 'pdb') {
    const raw = $('.pdb-id', s.el).value.trim();
    const parsed = parsePdbInput(raw);
    fd.append(k('pdb_id'), parsed ? parsed.id : raw);
    embeddedChain = parsed ? parsed.chain : '';
  }
  if (s.src === 'afdb') fd.append(k('af_id'), $('.af-id', s.el).value.trim());
  if (s.src === 'gallery') {
    fd.append(k('sid'), $('.sid', s.el).value.trim());
    if (suffix) fd.append(k('db'), activeDb());
  }
  if (s.src !== 'gallery') fd.append(k('chain'), $('.chain', s.el).value || embeddedChain || '');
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
  $('.slot-title', $('#slot-a')).textContent = mode === 'search' ? 'Query structure' : 'Structure A (reference)';
  const dbi = activeDbInfo();
  $('#run-label').textContent = mode === 'search' ? `Search ${dbi ? dbi.label.split(' ')[0] : 'database'}` : 'Align';
  renderExamples();
  refreshRun();
}

// ---------------------------------------------------------------- examples
function renderExamples() {
  const list = (EXAMPLES[state.mode] || []).filter(ex => !ex.db || !state.info || hasDb(ex.db));
  $('#examples').hidden = !list.length;
  $('#example-chips').innerHTML = list.map((ex, i) => {
    const cls = ex.src ? ex.src : (ex.a.src === ex.b.src ? ex.a.src : 'mixed');
    const id = ex.value || `${ex.a.value} / ${ex.b.value}`;
    const action = ex.src === 'pdb' ? 'Fetch from RCSB PDB and search'
      : ex.src === 'afdb' ? 'Fetch the AlphaFold DB model and search'
      : state.mode === 'align' ? 'Load both structures and align' : 'Search with a gallery domain (instant)';
    const tip = `${ex.label} · ${id} — ${action}`;
    return `<button class="chip" data-i="${i}" title="${esc(tip)}"><span class="tag ${cls}">${esc(ex.tag)}</span><span class="chip-label">${esc(ex.label)}</span><small class="chip-sub">${esc(ex.sub || id)}</small></button>`;
  }).join('');
  $$('#example-chips .chip').forEach(c => c.onclick = () => runExample(list[+c.dataset.i]));
  refreshRun();
}

async function runExample(ex) {
  if (state.busy) return;
  if (ex.db) setDb(ex.db);
  const st = $('#status'); st.classList.remove('err');
  if (state.mode === 'align') {
    const okA = await state.slots['slot-a'].loadId(ex.a.src, ex.a.value);
    const okB = await state.slots['slot-b'].loadId(ex.b.src, ex.b.value);
    if (okA && okB) run();
    return;
  }
  st.innerHTML = ex.src === 'gallery' ? '' : `<span class="spinner"></span>Fetching ${esc(ex.value)} from ${ex.src === 'pdb' ? 'RCSB PDB' : 'AlphaFold DB'}...`;
  const ok = await state.slots['slot-a'].loadId(ex.src, ex.value);
  if (ok) run();
  else if (!st.classList.contains('err')) st.textContent = '';
}

// ---------------------------------------------------------------- share links
function shareParams() {
  const s = state.slots['slot-a'];
  const p = new URLSearchParams();
  const keep = new URLSearchParams(location.search).get('api');
  if (keep) p.set('api', keep);
  if (s.src === 'pdb') {
    const parsed = parsePdbInput($('.pdb-id', s.el).value);
    p.set('pdb', parsed ? parsed.id : $('.pdb-id', s.el).value.trim());
  }
  else if (s.src === 'afdb') p.set('af', $('.af-id', s.el).value.trim());
  else if (s.src === 'gallery') p.set('sid', $('.sid', s.el).value.trim());
  else return null;
  if (s.src !== 'gallery' && s.chains.length > 1) p.set('chain', $('.chain', s.el).value);
  p.set('db', activeDb());
  return p;
}

async function applyUrlQuery() {
  const p = new URLSearchParams(location.search);
  const src = p.get('pdb') ? 'pdb' : p.get('af') ? 'afdb' : p.get('sid') ? 'gallery' : null;
  if (!src) return;
  const value = (p.get('pdb') || p.get('af') || p.get('sid') || '').trim().slice(0, 64);
  if (!/^[A-Za-z0-9._:-]{2,64}$/.test(value)) return;
  if (p.get('db')) setDb(p.get('db'));
  const s = state.slots['slot-a'];
  const ok = await s.loadId(src, value);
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
      fd.append('top', $('#top').value);
      fd.append('mode', $('#score-mode').value);
      fd.append('exclude_self', $('#exclude-self').checked);
      const r = await api('/api/search', fd);
      const rt = performance.now() - t0;
      showSearch(r, rt);
      const tm = r.timing_ms || {};
      const kern = tm.kernel != null ? tm.kernel : r.seconds * 1000;
      const parts = tm.kernel != null ? ` (Stage 1 ${fmtMs(tm.stage1)} ms · Stage 2 ${fmtMs(tm.stage2)} ms)` : '';
      st.innerHTML = `Searched <b>${r.searched.toLocaleString()}</b> ${esc(r.db_label.split(' ')[0])} domains in <b>${fmtMs(kern)} ms</b>${parts}. ` +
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

function showSearch(r, rt) {
  state.result = r; state.searchDbKind = r.db_kind; state.hits = r.hits; state.query = r.query;
  $('#results').hidden = false; $('#results').classList.remove('single');
  const cath = r.db_kind === 'cath';
  $('#hits-title').textContent = `${r.hits.length} hits for ${r.query.label} (${r.query.L} aa)`;
  $('#hits-sub').textContent = `${r.db_label} · ${r.searched.toLocaleString()} domains · Stage-1 shortlist top ${r.stage1_topk} · ${r.mode === '3d' ? '3D-rescored' : '1D SW'}` +
    (r.scoring_profile && r.scoring_profile.sva_applied ? ' · calibrated' : '');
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
    $('#detail-desc').textContent = 'No database domain passed the Stage-2 alignment.';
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
      <td class="num muted">${h.rank}</td>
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
    ? ['rank', 'sid', 'cath_code', 'class', 'architecture', 'topology', 'homology', 'protein', 'species', 'length', 'score', 'p_topology', 'p_homology', 'p_s35', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned']
    : ['rank', 'sid', 'sccs', 'class', 'fold', 'superfamily', 'family', 'protein', 'species', 'length', 'score', 'p_fold', 'p_sfam', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned'];
  const rows = state.hits.map(h => {
    const commonTail = [
      h.superposition ? h.superposition.tm_query.toFixed(4) : '',
      h.superposition ? h.superposition.tm_target.toFixed(4) : '',
      h.lddt, h.approx_tm,
      h.superposition ? h.superposition.rmsd.toFixed(3) : '',
      h.identity, h.aligned,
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
      database: { id: r.db, label: r.db_label, kind: r.db_kind, searched: r.searched, stage1_topk: r.stage1_topk },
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
    $('#token-box').hidden = !state.info.auth;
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
    const dbSummary = dbs.map(d => `${d.label}: ${d.n_domains.toLocaleString()}`).join(' · ');
    $('#assets-line').textContent = `Engine: ${state.info.engine} · ${state.info.threads} threads · ${dbSummary} · Rate limit: ${state.info.rate_limit_rpm} req/min/IP`;
    setMode('search');
    if (!state.info.auth || token) applyUrlQuery();
  } catch (e) {
    $('#status').textContent = `Could not reach 0p API${API_BASE ? ' (' + API_BASE + ')' : ''}: ${e.message}`;
    $('#status').classList.add('err');
  }
});
