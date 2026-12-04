'use strict';
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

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

const state = {
  mode: 'search',
  slots: {},
  result: null,
  hits: [],
  sel: null,
  viewer: null,
  style: 'cartoon',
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

// ---------------------------------------------------------------- structure slots
function makeSlot(id, title) {
  const el = $('#' + id);
  el.replaceChildren($('#slot-tpl').content.cloneNode(true));
  $('.slot-title', el).textContent = title;
  const s = { el, src: 'file', file: null, chains: [], key: id };
  state.slots[id] = s;
  const note = (t, err) => { const n = $('.slot-note', el); n.textContent = t || ''; n.classList.toggle('err', !!err); };
  s.note = note;

  $$('.seg button', el).forEach(b => b.onclick = () => {
    s.src = b.dataset.src;
    $$('.seg button', el).forEach(x => x.classList.toggle('on', x === b));
    $$('.src', el).forEach(x => x.hidden = !x.classList.contains('src-' + s.src));
    $('.chain-row', el).hidden = s.src === 'gallery' || !s.chains.length || s.chainsFor !== s.src;
    note('');
    refreshRun();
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
    clearTimeout(pdbTimer); s.chains = []; $('.chain-row', el).hidden = true; refreshRun();
    const v = pdbIn.value.trim();
    if (v.length !== 4) { note(v ? 'PDB IDs have 4 characters' : ''); return; }
    pdbTimer = setTimeout(() => { const fd = new FormData(); fd.append('pdb_id', v); loadChains(s, fd, 'pdb'); }, 300);
  };

  const afIn = $('.af-id', el);
  let afTimer;
  afIn.oninput = () => {
    clearTimeout(afTimer); s.chains = []; $('.chain-row', el).hidden = true; refreshRun();
    const v = afIn.value.trim();
    if (v.length < 6) { note(v ? 'Enter a UniProt accession (e.g. P00533, A0A7C5SD50)' : ''); return; }
    afTimer = setTimeout(() => { const fd = new FormData(); fd.append('af_id', v); loadChains(s, fd, 'afdb'); }, 400);
  };

  const sidIn = $('.sid', el), list = $('.ac-list', el);
  let acTimer, acItems = [], acHl = -1;
  const pick = it => {
    sidIn.value = it.sid;
    list.hidden = true;
    note(`${it.sccs ? it.sccs + ' · ' : ''}${it.protein} · ${it.L} residues`);
    refreshRun();
  };
  sidIn.oninput = () => {
    clearTimeout(acTimer); refreshRun();
    const q = sidIn.value.trim();
    if (q.length < 2) { list.hidden = true; return; }
    acTimer = setTimeout(async () => {
      try {
        acItems = await api('/api/domains?db=' + encodeURIComponent(activeDb()) + '&q=' + encodeURIComponent(q));
      } catch (e) { note(e.message, true); return; }
      acHl = -1;
      list.innerHTML = acItems.map((it, i) =>
        `<li data-i="${i}"><span class="mono">${esc(it.sid)}</span><small>${esc(it.sccs ? it.sccs + ' · ' : '')}${esc(it.protein)}</small></li>`
      ).join('');
      list.hidden = !acItems.length;
      $$('li', list).forEach(li => li.onmousedown = e => { e.preventDefault(); pick(acItems[+li.dataset.i]); });
    }, 150);
  };
  sidIn.onkeydown = e => {
    if (list.hidden) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); acHl = (acHl + (e.key === 'ArrowDown' ? 1 : -1) + acItems.length) % acItems.length;
      $$('li', list).forEach((li, i) => li.classList.toggle('hl', i === acHl));
    } else if (e.key === 'Enter' && acHl >= 0) { e.preventDefault(); pick(acItems[acHl]); }
  };
  sidIn.onblur = () => setTimeout(() => list.hidden = true, 100);
  return s;
}

async function loadChains(s, fd, src) {
  s.note('Reading chains...');
  s.chains = [];
  try {
    const r = await api('/api/chains', fd);
    s.chains = r.chains; s.chainsFor = src;
    const sel = $('.chain', s.el);
    sel.innerHTML = r.chains.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${c.n} residues</option>`).join('');
    $('.chain-row', s.el).hidden = r.chains.length <= 1;
    s.note(r.chains.length ? `${r.chains.length} protein chain${r.chains.length > 1 ? 's' : ''} (${r.chains[0].n} aa)` : 'No protein chain found', !r.chains.length);
  } catch (e) { s.note(e.message, true); }
  refreshRun();
}

function slotReady(s) {
  if (s.src === 'file') return !!s.file && s.chains.length > 0 && s.chainsFor === 'file';
  if (s.src === 'pdb') return $('.pdb-id', s.el).value.trim().length === 4 && s.chains.length > 0 && s.chainsFor === 'pdb';
  if (s.src === 'afdb') return $('.af-id', s.el).value.trim().length >= 6 && s.chains.length > 0 && s.chainsFor === 'afdb';
  return $('.sid', s.el).value.trim().length >= 4;
}

function appendSlot(fd, s, suffix) {
  const k = n => suffix ? `${n}_${suffix}` : n;
  if (s.src === 'file') fd.append(k('file'), s.file);
  if (s.src === 'pdb') fd.append(k('pdb_id'), $('.pdb-id', s.el).value.trim());
  if (s.src === 'afdb') fd.append(k('af_id'), $('.af-id', s.el).value.trim());
  if (s.src === 'gallery') {
    fd.append(k('sid'), $('.sid', s.el).value.trim());
    if (suffix) fd.append(k('db'), activeDb());
  }
  if (s.src !== 'gallery') fd.append(k('chain'), $('.chain', s.el).value || '');
}

function refreshRun() {
  const a = state.slots['slot-a'], b = state.slots['slot-b'];
  const ok = state.mode === 'search' ? slotReady(a) : slotReady(a) && slotReady(b);
  $('#run').disabled = !ok || state.busy;
}

function setMode(mode) {
  state.mode = mode;
  $$('.tab').forEach(t => { const on = t.dataset.mode === mode; t.classList.toggle('active', on); t.setAttribute('aria-selected', on); });
  $('#slot-b').hidden = mode !== 'align';
  $('#search-opts').hidden = mode !== 'search';
  $('.slot-title', $('#slot-a')).textContent = mode === 'search' ? 'Query structure' : 'Structure A (reference)';
  const dbi = activeDbInfo();
  $('#run').textContent = mode === 'search' ? `Search ${dbi ? dbi.label.split(' ')[0] : 'database'}` : 'Align';
  refreshRun();
}

// ---------------------------------------------------------------- run
async function run() {
  state.busy = true; refreshRun();
  const st = $('#status'); st.classList.remove('err');
  const dbi = activeDbInfo();
  const label = state.mode === 'search'
    ? `Searching ${dbi ? dbi.n_domains.toLocaleString() : ''} targets in ${dbi ? dbi.label : activeDb()}`
    : 'Aligning';
  st.innerHTML = `<span class="spinner"></span>${label}...`;
  try {
    const fd = new FormData();
    if (state.mode === 'search') {
      appendSlot(fd, state.slots['slot-a']);
      fd.append('db', activeDb());
      fd.append('top', $('#top').value);
      fd.append('mode', $('#score-mode').value);
      fd.append('exclude_self', $('#exclude-self').checked);
      const r = await api('/api/search', fd);
      showSearch(r);
      const tm = r.timing_ms || {};
      const speedTxt = tm.kernel != null
        ? `${tm.kernel.toFixed(0)} ms kernel (Stage 1: ${tm.stage1.toFixed(1)} ms, Stage 2: ${tm.stage2.toFixed(1)} ms; ${tm.total.toFixed(0)} ms total)`
        : `${(r.seconds * 1000).toFixed(0)} ms`;
      st.textContent = `Searched ${r.searched.toLocaleString()} domains in ${r.db_label} (top-${r.stage1_topk} Stage-1 shortlist) in ${speedTxt}. Showing top ${r.hits.length}.`;
    } else {
      appendSlot(fd, state.slots['slot-a'], 'a');
      appendSlot(fd, state.slots['slot-b'], 'b');
      fd.append('mode', $('#score-mode').value);
      const r = await api('/api/align', fd);
      showPair(r);
      st.textContent = `Aligned in ${r.total_ms != null ? r.total_ms.toFixed(0) : (r.seconds * 1000).toFixed(0)} ms.`;
    }
  } catch (e) {
    st.textContent = e.message; st.classList.add('err');
  } finally {
    state.busy = false; refreshRun();
  }
}

// ---------------------------------------------------------------- search results
function showSearch(r) {
  state.result = r; state.searchDbKind = r.db_kind; state.hits = r.hits; state.query = r.query;
  $('#results').hidden = false; $('#results').classList.remove('single');
  $('#hits-title').textContent = `${r.hits.length} hits for ${r.query.label} (${r.query.L} aa)`;
  $('#th-prob').textContent = r.db_kind === 'cath' ? 'P(Top)' : 'P(Fold)';
  $('#filter').value = '';
  renderHits();
  if (r.hits.length) selectHit(r.hits[0]);
}

function renderHits() {
  const f = $('#filter').value.trim().toLowerCase();
  const rows = state.hits.filter(h => !f || [h.sid, h.sccs, h.fold, h.superfamily, h.family, h.protein, h.species, h.cl].join(' ').toLowerCase().includes(f));
  const maxS = Math.max(1, ...state.hits.map(h => h.score));
  $('#hits').innerHTML = rows.length ? rows.map(h => {
    const tm = h.superposition ? h.superposition.tm_query : 0;
    const pf = h.p_fold != null ? h.p_fold : null;
    const pfTxt = pf != null ? `${Math.round(pf * 100)}%` : '-';
    const clsHtml = h.family || h.superfamily
      ? `<span class="sccs">${esc(h.sccs)}</span><span class="fam">${esc(h.family || h.superfamily)}</span><small>${esc(h.superfamily && h.family ? h.superfamily + ' · ' : '')}${esc(h.fold)}</small>`
      : `<span class="sccs">${esc(h.sccs || '-')}</span><small>${esc(h.cl)}</small>`;
    return `<tr data-sid="${esc(h.sid)}" class="${state.sel && state.sel.sid === h.sid ? 'sel' : ''}">
      <td class="num muted">${h.rank}</td>
      <td class="dom"><span class="mono">${esc(h.sid)}</span><small>${esc(h.protein)}</small><small>${esc((h.species || '').replace(/\s*\[TaxId.*\]/, ''))}</small></td>
      <td class="cls">${clsHtml}</td>
      <td class="num">${h.score.toFixed(1)}<span class="bar" style="width:${Math.round(24 * Math.max(0, h.score) / maxS)}px"></span></td>
      <td class="num ${pf != null && pf >= 0.5 ? 'prob-hi' : ''}">${pfTxt}</td>
      <td class="num ${tm >= 0.5 ? 'tm-hi' : ''}">${tm.toFixed(2)}</td>
      <td class="num">${h.lddt.toFixed(2)}</td>
      <td class="num">${Math.round(100 * h.identity)}</td>
      <td class="num">${h.aligned}</td></tr>`;
  }).join('') : `<tr><td colspan="9" class="empty">No hits match the filter.</td></tr>`;
  $$('#hits tr[data-sid]').forEach(tr => tr.onclick = () => selectHit(state.hits.find(h => h.sid === tr.dataset.sid)));
}

function externalLinks(h, dbKind) {
  const links = [];
  if (dbKind === 'scope') links.push(`<a href="https://scop.berkeley.edu/sid=${esc(h.sid)}" target="_blank" rel="noopener">SCOPe</a>`);
  if (dbKind === 'cath') links.push(`<a href="https://www.cathdb.info/version/latest/domain/${esc(h.sid)}" target="_blank" rel="noopener">CATH</a>`);
  if (dbKind === 'afdb') {
    const acc = h.sid.replace(/^AF-/, '').split('-')[0];
    links.push(`<a href="https://alphafold.ebi.ac.uk/entry/${esc(acc)}" target="_blank" rel="noopener">AlphaFold DB</a>`);
  }
  if (h.pdb && h.pdb.length === 4) {
    links.push(`<a href="https://www.rcsb.org/structure/${esc(h.pdb)}" target="_blank" rel="noopener">RCSB ${esc(h.pdb.toUpperCase())}</a>`);
  }
  return links.join(' · ');
}

async function selectHit(h) {
  state.sel = h;
  const dbId = state.result.db;
  const dbKind = state.result.db_kind;
  $$('#hits tr').forEach(tr => tr.classList.toggle('sel', tr.dataset.sid === h.sid));
  $('#detail-title').textContent = `${state.query.label} <-> ${h.sid}`;
  const lineage = [h.cl, h.fold, h.superfamily, h.family].filter(Boolean).join(' > ');
  const ext = externalLinks(h, dbKind);
  $('#detail-desc').innerHTML = `<b>${esc(h.protein)}</b>${h.species ? ' · ' + esc(h.species) : ''}<br><span class="muted">${esc(lineage)}</span>${ext ? ' · ' + ext : ''}`;
  renderMetrics(h, state.query.L, h.L, false, dbKind);
  let tpdb = '';
  try { tpdb = await api(`/api/structure/${encodeURIComponent(dbId)}/${encodeURIComponent(h.sid)}`); } catch (e) { $('#status').textContent = e.message; }
  if (state.sel !== h) return;
  state.pair = { qLabel: state.query.label, tLabel: h.sid, qpdb: state.query.pdb, tpdb, res: h };
  draw();
}

// ---------------------------------------------------------------- pair result
function showPair(r) {
  state.result = r; state.sel = null;
  $('#results').hidden = false; $('#results').classList.add('single');
  $('#detail-title').textContent = `${r.query.label} <-> ${r.target.label}`;
  $('#detail-desc').innerHTML = `${esc(r.query.label)}: ${r.query.L} residues · ${esc(r.target.label)}: ${r.target.L} residues`;
  renderMetrics(r, r.query.L, r.target.L, true, null);
  state.pair = { qLabel: r.query.label, tLabel: r.target.label, qpdb: r.query.pdb, tpdb: r.target.pdb, res: r };
  draw();
}

function renderMetrics(h, qL, tL, pair, dbKind) {
  const s = h.superposition;
  const m = [
    ['0p score', h.score.toFixed(1)],
  ];
  if (h.p_fold != null) {
    const flab = dbKind === 'cath' ? 'P(Topology)' : 'P(Fold)';
    const slab = dbKind === 'cath' ? 'P(Homology)' : 'P(Superfam)';
    m.push([flab, `${Math.round(h.p_fold * 100)}%`, 'Venn-Abers calibrated probability']);
    m.push([slab, `${Math.round(h.p_sfam * 100)}%`, 'Venn-Abers calibrated probability']);
  }
  m.push(
    [pair ? 'TM (by A)' : 'TM (query)', s ? s.tm_query.toFixed(3) : '-', 'TM-score normalized by query length'],
    [pair ? 'TM (by B)' : 'TM (hit)', s ? s.tm_target.toFixed(3) : '-', 'TM-score normalized by target length'],
    ['lDDT', h.lddt.toFixed(3)],
    ['RMSD Å', s ? s.rmsd.toFixed(2) : '-', 'over all aligned pairs'],
    ['Core', s ? `${s.n_core}` : '-', 'aligned pairs within 5 Å after superposition'],
    ['Aligned', `${h.aligned}`, `of ${qL} / ${tL} residues`],
    ['Identity', `${Math.round(100 * h.identity)}%`],
  );
  $('#metrics').innerHTML = m.map(([k, v, t]) => `<div class="metric" title="${esc(t || '')}"><b>${esc(v)}</b><span>${esc(k)}</span></div>`).join('');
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
  const bg = css('--card') || '#ffffff', m = parseInt(bg.replace('#', ''), 16);
  const mix = (a, c) => Math.round(a * (1 - f) + c * f);
  return '#' + [mix(r, m >> 16), mix(g, (m >> 8) & 255), mix(b, m & 255)].map(v => v.toString(16).padStart(2, '0')).join('');
}

function draw() {
  const p = state.pair; if (!p) return;
  const r = p.res, sup = r.superposition;
  const tpdb = sup && p.tpdb ? transformPdb(p.tpdb, sup.R, sup.t) : p.tpdb;
  p.tpdbFit = tpdb;
  $('#lg-q').textContent = p.qLabel; $('#lg-t').textContent = p.tLabel;
  if (!window.$3Dmol) { $('#viewer').innerHTML = '<p class="empty">3D viewer did not load.</p>'; renderAln(); return; }
  if (!state.viewer) state.viewer = $3Dmol.createViewer($('#viewer'), { backgroundColor: css('--card') || 'white', antialias: true });
  const v = state.viewer;
  v.setBackgroundColor(css('--card') || 'white');
  v.removeAllModels(); v.removeAllLabels();
  const mq = v.addModel(p.qpdb, 'pdb'), mt = v.addModel(tpdb || '', 'pdb');
  const qa = r.path.map(x => x[0] + 1), ta = r.path.map(x => x[1] + 1);
  const qc = css('--q'), tc = css('--t');
  if (state.style === 'trace') {
    mq.setStyle({}, { cartoon: { style: 'trace', color: pale(qc, .7), thickness: 0.3 } });
    mt.setStyle({}, { cartoon: { style: 'trace', color: pale(tc, .7), thickness: 0.3 } });
    mq.setStyle({ resi: qa }, { cartoon: { style: 'trace', color: qc, thickness: 0.45 } });
    mt.setStyle({ resi: ta }, { cartoon: { style: 'trace', color: tc, thickness: 0.45 } });
  } else {
    const st = c => ({ cartoon: { color: c, thickness: 0.6 } });
    mq.setStyle({}, st(pale(qc, .72))); mt.setStyle({}, st(pale(tc, .72)));
    mq.setStyle({ resi: qa }, st(qc)); mt.setStyle({ resi: ta }, st(tc));
  }
  v.zoomTo({ model: mq }); v.render();
  v.spin(state.spin ? 'y' : false);
  renderAln();
}

function renderAln() {
  const p = state.pair, r = p.res, a = r.aln, d = r.superposition ? r.superposition.dist : null;
  if (!a.q) { $('#aln').innerHTML = '<p class="empty">No aligned region.</p>'; return; }
  const cols = [];
  let qi = a.q_start, ti = a.t_start, k = 0;
  for (let c = 0; c < a.q.length; c++) {
    const qg = a.q[c] === '-', tg = a.t[c] === '-';
    const col = { q: a.q[c], t: a.t[c], qi: qg ? null : qi, ti: tg ? null : ti, id: a.mid[c] === '|' };
    if (!qg && !tg) { col.k = k; col.dist = d ? d[k] : null; k++; }
    if (!qg) qi++; if (!tg) ti++;
    cols.push(col);
  }
  const cls = x => x == null ? '' : x < 2 ? 'd1' : x < 4 ? 'd2' : x < 8 ? 'd3' : 'd4';
  const W = 60, out = [];
  const short = s => s.length > 9 ? s.slice(0, 9) : s;
  for (let s = 0; s < cols.length; s += W) {
    const blk = cols.slice(s, s + W);
    const fq = blk.find(c => c.qi != null), ft = blk.find(c => c.ti != null);
    const row = (key, lab, first) => `<div><span class="lab">${esc(short(lab))}</span><span class="pos">${String(first ? first[key + 'i'] + 1 : '').padStart(5)} </span>` +
      blk.map(c => `<span class="c ${c[key] === '-' ? 'gap' : c.id ? 'id' : ''}" data-k="${c.k ?? ''}" title="${c.k != null ? `${c.q}${c.qi + 1} <-> ${c.t}${c.ti + 1}${c.dist != null ? ` · ${c.dist.toFixed(1)} Å` : ''}` : ''}">${esc(c[key])}</span>`).join('') + '</div>';
    const bar = `<div class="bar-row"><span class="lab"></span><span class="pos">${' '.repeat(6)}</span>` + blk.map(c => `<span class="c ${cls(c.dist)}"></span>`).join('') + '</div>';
    out.push(`<div class="blk">${row('q', p.qLabel, fq)}${bar}${row('t', p.tLabel, ft)}</div>`);
  }
  $('#aln').innerHTML = out.join('');
  $$('#aln .c[data-k]').forEach(el => {
    if (el.dataset.k === '') return;
    el.onmouseenter = () => {
      const k = +el.dataset.k, [i, j] = r.path[k];
      $$(`#aln .c[data-k="${k}"]`).forEach(x => x.classList.add('hov'));
      const v = state.viewer; if (!v) return;
      v.removeAllLabels();
      const m = v.getModel(0), n = v.getModel(1);
      const qa = m.selectedAtoms({ resi: i + 1, atom: 'CA' })[0], ta = n.selectedAtoms({ resi: j + 1, atom: 'CA' })[0];
      if (qa) v.addLabel(`${qa.resn}${i + 1}`, { position: qa, backgroundColor: css('--q'), fontColor: 'white', fontSize: 11, backgroundOpacity: .9 });
      if (ta) v.addLabel(`${ta.resn}${j + 1}`, { position: ta, backgroundColor: css('--t'), fontColor: 'white', fontSize: 11, backgroundOpacity: .9 });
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

function setupDownloads() {
  $('#csv').onclick = () => {
    const isCath = state.searchDbKind === 'cath';
    const head = isCath
      ? ['rank', 'sid', 'cath_code', 'class', 'architecture', 'topology', 'homology', 'protein', 'species', 'length', 'score', 'p_topology', 'p_homology', 'p_s35', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned']
      : ['rank', 'sid', 'sccs', 'class', 'fold', 'superfamily', 'family', 'protein', 'species', 'length', 'score', 'p_fold', 'p_sfam', 'tm_query', 'tm_hit', 'lddt', 'approx_tm', 'rmsd', 'identity', 'aligned'];
    const q = v => `"${String(v ?? '').replace(/"/g, '""')}"`;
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
        ].map(q).join(',');
      }
      return [
        h.rank, h.sid, h.sccs, h.cl, h.fold, h.superfamily, h.family, h.protein, h.species, h.L, h.score,
        h.p_fold ?? '', h.p_sfam ?? '',
        ...commonTail,
      ].map(q).join(',');
    });
    download(`0p_search_${safe(state.query.label)}.csv`, [head.join(','), ...rows].join('\n'), 'text/csv');
  };
  $('#dl-pdb').onclick = () => {
    const p = state.pair; if (!p) return;
    const strip = s => s.split('\n').filter(l => l.startsWith('ATOM')).join('\n');
    const text = `MODEL        1\n${strip(p.qpdb)}\nENDMDL\nMODEL        2\n${strip(p.tpdbFit || p.tpdb).replace(/^(ATOM.{17})A/gm, '$1B')}\nENDMDL\nEND\n`;
    download(`0p_${safe(p.qLabel)}_${safe(p.tLabel)}.pdb`, text);
  };
  $('#dl-fasta').onclick = () => {
    const p = state.pair; if (!p) return;
    const a = p.res.aln;
    download(`0p_${safe(p.qLabel)}_${safe(p.tLabel)}.fasta`, `>${p.qLabel} ${a.q_start + 1}-\n${a.q}\n>${p.tLabel} ${a.t_start + 1}-\n${a.t}\n`);
  };
}

// ---------------------------------------------------------------- init
window.addEventListener('DOMContentLoaded', async () => {
  makeSlot('slot-a', 'Query structure');
  makeSlot('slot-b', 'Structure B (superposed onto A)');
  $$('.tab').forEach(t => t.onclick = () => setMode(t.dataset.mode));
  $('#db-select').onchange = () => setMode(state.mode);
  $('#run').onclick = run;
  $('#filter').oninput = renderHits;
  $$('.view-btns button[data-style]').forEach(b => b.onclick = () => { state.style = b.dataset.style; draw(); });
  $('#spin').onclick = () => { state.spin = !state.spin; if (state.viewer) state.viewer.spin(state.spin ? 'y' : false); };
  setupDownloads();

  const tokIn = $('#token');
  tokIn.value = token;
  tokIn.oninput = () => {
    token = tokIn.value.trim();
    try { localStorage.setItem(TOKEN_KEY, token); } catch (e) {}
  };

  try {
    state.info = await api('/api/info');
    $('#token-box').hidden = !state.info.auth;
    const dbSel = $('#db-select');
    dbSel.innerHTML = (state.info.databases || []).map(d =>
      `<option value="${esc(d.id)}"${d.id === state.info.default_db ? ' selected' : ''}>${esc(d.label)}</option>`
    ).join('');
    if (!state.info.has_tmalign) {
      $('#score-mode').value = '1d';
      $('#score-mode option[value="3d"]').disabled = true;
    }
    const dbSummary = (state.info.databases || []).map(d => `${d.label}: ${d.n_domains.toLocaleString()}`).join(' · ');
    $('#assets-line').textContent = `Engine: ${state.info.engine} · ${state.info.threads} threads · ${dbSummary} · Rate limit: ${state.info.rate_limit_rpm} req/min/IP`;
    setMode('search');
  } catch (e) {
    $('#status').textContent = `Could not reach 0p API${API_BASE ? ' (' + API_BASE + ')' : ''}: ${e.message}`;
    $('#status').classList.add('err');
  }
});
