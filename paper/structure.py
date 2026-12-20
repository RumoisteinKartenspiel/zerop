"""Nature Methods structure (review 2026-12-18): main text (6 display items) -> Extended Data (10 items) -> Supplementary
Information. Takes the cell lists of make_notebooks.py, splits them into blocks at '### ' / '## ' headers, relabels them and
returns three cell lists. Main text cites Extended Data (ED) and Supplementary (SI) items by their new labels."""
import re
import nbformat as nbf
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell

# old header prefix -> (part, new label, order)
MAP = [
    ("Fig. 5 / Table 12.", "main", "Fig. 1.", 1), ("Table 14.", "main", "Table 1.", 2), ("Table 13.", "main", "Table 2.", 3),
    ("Table 1b.", "main", "Table 3.", 4), ("Table 2a.", "main", "Table 4.", 5), ("Fig. 4 / Table 3.", "main", "Fig. 2.", 6),
    ("Table 1.", "ed", "Extended Data Table 1.", 1), ("Table 2.", "ed", "Extended Data Table 2.", 2),
    ("Table 12b.", "ed", "Extended Data Table 3.", 3), ("Table 15.", "ed", "Extended Data Table 4.", 4),
    ("Table 11.", "ed", "Extended Data Table 5.", 5), ("Table 7.", "ed", "Extended Data Table 6.", 6),
    ("Table 6.", "ed", "Extended Data Table 7.", 7), ("Table 10.", "ed", "Extended Data Table 8.", 8),
    ("Fig. 1.", "si", "Supplementary Fig. 1.", 1), ("Fig. 2.", "si", "Supplementary Fig. 2.", 2), ("Fig. 3.", "si", "Supplementary Fig. 3.", 3),
    ("Table 9.", "si", "Supplementary Table 6.", 6), ("Table 8.", "si", "Supplementary Table 7.", 7),
]
# in-text references, old -> new (applied to every markdown/code cell; longest first, placeholders avoid chains)
REF = [("Fig. 5 / Table 12", "Fig. 1"), ("Fig. 4 / Table 3", "Fig. 2"), ("Table 12b", "Extended Data Table 3"), ("Table 1b", "Table 3"),
       ("Table 2a", "Table 4"), ("Table 15", "Extended Data Table 4"), ("Table 14", "Table 1"), ("Table 13", "Table 2"),
       ("Table 12", "Fig. 1"), ("Table 11", "Extended Data Table 5"), ("Table 10", "Extended Data Table 8"),
       ("Table 9", "Supplementary Table 6"), ("Table 8", "Supplementary Table 7"), ("Table 7", "Extended Data Table 6"),
       ("Table 6", "Extended Data Table 7"), ("Table 2", "Extended Data Table 2"), ("Table 1", "Extended Data Table 1"),
       ("Table S4", "Supplementary Table 4"), ("Table S3", "Supplementary Table 3"), ("Table S2", "Supplementary Table 2"),
       ("Table S1", "Supplementary Table 1")]

def reref(s):
    keys = {}
    for i, (a, b) in enumerate(REF):
        tok = f"\x00{i}\x00"; s = re.sub(re.escape(a) + r"(?![0-9a-z])", tok, s); keys[tok] = b
    for t, b in keys.items(): s = s.replace(t, b)
    return s

def blocks(cells):
    out, cur = [], None
    for c in cells:
        h = c.source.lstrip() if c.cell_type == "markdown" else ""
        if h.startswith("#"):
            cur = [c]; out.append(cur)
        elif cur is None:
            cur = [c]; out.append(cur)
        else:
            cur.append(c)
    return out

def title(b):
    s = b[0].source if b[0].cell_type == "markdown" else ""
    s = re.sub(r"^## Results\n\n", "", s); m = re.match(r"#+ (.*)", s); return m.group(1) if m else ""

NM_ROBUST = code(r'''import json, os
R = '/home/noahh/frontier_testbed/zerop_master/e_review/nm/'
def J(p):
    try: return json.load(open(R + p))
    except Exception: return None
e8 = J('e8_truths.json'); e4 = J('e4_recall.json')
pick = lambda m: any(k in m for k in ('fs_gpu_default', 'fs_gpu_ms10keinf', 'fs_exhinf', 'v2_diag_r3d', 'K3000_swn', 'K10000_swn', 'pca256i8'))
rows = []
if e8:
    for m, v in e8.get('75M', {}).items():
        if pick(m): rows.append({'method': m[-70:], **{k: round(x, 3) for k, x in v.items() if k.startswith(('P@1000', 'ratio'))}})
show('**(a) Four truths and target length at 7.5 M** (NM-E8; 300 TEST queries; pooled Foldseek-TM-align truth).' if rows else '*(a) pending: zr_e8_truths.*')
display(pd.DataFrame(rows)) if rows else None
rows = []
if e4:
    for sc, r in e4['scales'].items():
        for m, v in r['methods'].items():
            if pick(m): rows.append({'N': sc, 'method': m[-70:], **{k: round(x, 3) for k, x in v.items()}})
show('**(b) Recall of the 100 nearest TM-align neighbours** (NM-E4; fixed truth size, comparable across N).' if rows else '*(b) pending: zr_e4_recall.*')
display(pd.DataFrame(rows)) if rows else None''')
NM_HELD = code(r'''import json, glob
R = '/home/noahh/frontier_testbed/zerop_master/e_review/nm/'
def J(p):
    try: return json.load(open(R + p))
    except Exception: return None
hb = J('e3/holdB75.json'); sc = J('e6/s3_scan32.json')
if hb:
    show('**(a) Held-out query set B at 7.5 M** (NM-E3; nothing chosen on B).')
    display(pd.DataFrame(hb['methods']).T.round(3))
else: show('*(a) pending: zr_e3_holdB75.*')
lad = [json.load(open(f)) for f in sorted(glob.glob(R + 'e5/fsgpu_*_r*.json'))]
if lad:
    t = pd.DataFrame(lad); t['ms_per_query'] = 1000 * t.wall_s / t.n_queries
    show('**(b) Foldseek-GPU timing ladder** (NM-E1; GPU-resident DB via gpuserver; median of 3 repeats).')
    display(t.groupby(['tag'])['ms_per_query'].median().round(1).to_frame())
else: show('*(b) pending: zr_e5_fsgpu_ladder.*')
if sc:
    show('**(c) Measured Stage-1 scan with 32 B codes up to 1 B entries on one A40** (NM-E6-lite; synthetic codes).')
    display(pd.DataFrame(sc).T[['N', 'B', 'mode', 'ms_per_query']])
else: show('*(c) pending: zr_e6_scan32.*')''')

NM_TIMED = code(r'''import json, os, re
R = '/home/noahh/frontier_testbed/zerop_master/e_review/'
def J(p):
    try: return json.load(open(R + p))
    except Exception: return None
def short(m):
    m = re.sub(r'^[A-Za-z0-9_]+:', '', m)
    K = re.search(r'_K(\d+)', m); K = K.group(1) if K else ''
    if 'u20_wccn' in m: return f'ours + Foldseek-GPU prefilter candidates, K {K}' + (' + 3D' if 'r3d' in m else '')
    if 'pca256i8' in m: return ('ours, WCCN' if 'wccn' in m else 'ours') + (' (ITQ 64 B codes)' if 'itq512' in m else ' (timed: 32 B codes)') + f', K {K}' + (' + 3D' if 'r3d' in m else '')
    for a, b in (('fs_gpu_default_all', 'Foldseek-GPU default'), ('fs_gpu_einf_all', 'Foldseek-GPU -e inf'), ('fs_gpu_ms10keinf_all', 'Foldseek-GPU max-seqs 10k, -e inf'),
                 ('fs_gpu_ms10k_all', 'Foldseek-GPU max-seqs 10k'), ('fs_exhinf_all', 'Foldseek exhaustive (CPU)'), ('v2_diag_r3d_all', 'zerop v2')):
        if m == a: return b
    return m.replace('dump50k.', '')
pt = J('e3/pooled_tm.json')
keep = lambda m: bool(re.search(r'(pca256i8\+csls@0\.004@all_K(3000|10000)|u20_wccn10k_km10k@all_K20000_swn_r3d3000$|^fs_gpu_(default|einf|ms10keinf)_all$|^v2_diag_r3d_all$)', m))
rows = []
if pt:
    for m, v in pt['scales']['75M']['methods'].items():
        if keep(m): rows.append({'method': short(m), 'P@100 (qTM)': round(v['P@100_query'], 3), 'P@1000 (qTM)': round(v['P@1000_query'], 3),
                                 'P@1000 (shorter)': round(v['P@1000_shorter'], 3)})
show('**(a) The timed configuration at 7.5 M** (NM-E2; 32 B ITQ codes, int8 PCA-256 rerank, lossy C-alpha store; pooled Foldseek TM-align truth, '
     '300 TEST queries). Rows with "wccn" are the same bytes with the WCCN metric (E2w, pending until run).' if rows else '*(a) pending: zr_e2_timed.*')
display(pd.DataFrame(rows).sort_values('P@1000 (qTM)')) if rows else None
e4 = J('nm/e4_recall.json'); rows = []
if e4:
    for m, v in e4['scales']['75M']['methods'].items():
        if keep(m) or m in ('fs_exhinf_all', 'fs_gpu_ms10k_all'): rows.append({'method': short(m), **{k: round(x, 3) for k, x in v.items()}})
show('**(b) Recall of the 100 nearest TM-align neighbours at 7.5 M** (NM-E4).' if rows else '*(b) pending.*')
display(pd.DataFrame(rows).sort_values('R@1000_top100_query')) if rows else None
rows = []
for f in ('nm/e4c_ceiling.json', 'nm/e4c_ceiling_w.json'):
    c = J(f)
    if c:
        for m, v in c['dumps'].items():
            if any(x == x for x in v.values()): rows.append({'Stage-1 shortlist': m.replace('dump50k.', '').replace('.npz', ''), **{k.replace('ceiling@', 'K='): round(x, 3) for k, x in v.items() if k.endswith('query')}})
show('**(c) Where recall is lost: share of the 100-neighbour truth inside the Stage-1 shortlist** (E4c; the ceiling of any rescoring). '
     'The final recall of each configuration equals its shortlist ceiling at its K, so the loss is in the first stage, not in the alignment.' if rows else '*(c) pending: zr_e4c_ceiling.*')
display(pd.DataFrame(rows).drop_duplicates()) if rows else None
''')

SI_X2 = code(r'''import json
try: d = json.load(open('/home/noahh/frontier_testbed/zerop_master/e_review/nm/x2/test_all.json'))
except Exception: d = None
if d:
    rows = [{'Stage 1': r['method'], 'bytes/entry in GPU (first pass)': r['bytes_per_entry'], 'second-pass entries': r.get('rerank_M', ''),
             **{f'{lv} R@{b}': round(v[i], 3) for lv in ('family', 'superfamily', 'fold') for i, b in enumerate(d['budgets']) if b != 3000 for v in [r['recall'][lv]]}}
            for r in d['runs'].values()]
    display(pd.DataFrame(rows))
else: show('*pending: zx2_qe_cascade.*')''')

ABSTRACT = md("""## Abstract

*Draft for Nature Methods, 2026-12-20. Every number in the Results is computed in the cells below from `paper/data` and the
review run records.*

Protein structure databases now hold hundreds of millions of predicted models and will soon reach a billion. Searching them
is limited less by alignment speed than by memory: the fastest GPU tools keep 6 to 18 bytes per residue on disk and must hold
their index in GPU memory. We show that a structure search can store almost nothing and recompute the rest on the GPU at query
time. Each entry is kept as a 32-byte binary code for the first-stage scan, a lossy C-alpha trace (delta 0.45 Angstrom) and its
sequence, 1.7 bytes per residue in total; the 3Di string, the alignment features and the vectors for reranking are rebuilt on
the GPU from the trace. At 7.5 million AlphaFold entries this database is 7 to 11 times smaller than those of Foldseek-GPU and
zerop v2 (Table 1). The first-stage scan of a billion entries runs resident on one 48 GB GPU in 27 ms per query, and an 8-byte
pre-scan cuts that memory fourfold without loss of recall. With a 10,000-entry shortlist our precision at depth 1,000 lies
between the default and the most sensitive Foldseek-GPU setting and below zerop v2 (Fig. 1, Extended Data Table 11); on
SCOPe40 test folds and CATH S40 it is more accurate than Foldseek-GPU at similar time (Tables 3 and 4). The loss at scale lies
entirely in the first stage: every candidate that reaches the alignment stage is ranked correctly, but the embedding shortlist
holds only 33-48 % of the 100 nearest TM-align neighbours (Extended Data Table 11c).""")
INTRO = md("""## Introduction

1. The AlphaFold database (214 M models), ESMAtlas (600 M) and metagenomic collections push structure databases towards 10^9
   entries. At that size the bytes per residue decide which hardware can search them (Table 1).
2. Foldseek-GPU (ref.) and zerop v2 (ref.) are the fastest structure search tools; both store 3Di/feature strings, C-alpha
   coordinates and an index, and the GPU-resident part grows linearly with the database.
3. We ask whether a search can keep only a minimal code per entry and recompute everything else on the GPU, and what that costs
   in accuracy and time. We compare against both tools on their own benchmarks (Extended Data Table 1) and on 7.5 M AFDB entries
   with truths that no method's list defines (Fig. 1, Extended Data Tables 9-11).""")
RESULTS = md("""## Results

**Store minimal, recompute on the GPU.** Table 1 gives disk, GPU memory, time per query and accuracy at 7.5 M entries and
extrapolated to 1 B for our compact store, Foldseek-GPU and zerop v2. Foldseek's 7.5 M database takes 18.1 GB, 11.9 GB of it
C-alpha coordinates that its search needs (results change without them; Extended Data Table 10). Our lossy trace costs 1.26
bytes per residue and changes accuracy by less than the bootstrap interval (Extended Data Table 4); decoding the 3,000
candidates of a query from it takes 6-10 ms. The first-stage scan of 32-byte codes was measured resident on one A40 up to 1 B
entries (27 ms per query) and streamed from host memory at 2 B (50-112 ms; Extended Data Table 10c). A cascade from 8-byte to
32-byte codes keeps 1 % of the database for the second pass and gives the same recall as the full 32-byte scan at 7.5 M (0.555
vs 0.560 superfamily recall at 10,000), which would put 4 B entries on one GPU (Supplementary Table 8).

**Accuracy against time at scale.** Fig. 1 shows precision against time at 0.5, 5 and 7.5 M entries on two truths; Extended
Data Table 11a scores exactly the configuration that is timed. With a 3,000-entry shortlist its precision at 1,000 is 0.59, as
Foldseek-GPU default (0.56) and below its most sensitive setting (0.73) and zerop v2 (0.70); with 10,000 entries and 3D
rescoring it reaches 0.68. Foldseek-GPU default takes 83 ms per query at 7.5 M and its most sensitive setting 212 ms
(Extended Data Table 10b). The same ordering holds on a held-out query set on which nothing was chosen (Extended Data Table
10a), on four truth definitions (Extended Data Table 9a) and on the recall of the 100 nearest TM-align neighbours (Extended
Data Tables 9b and 11b). That recall shows where accuracy is lost: the share of those neighbours in the Stage-1 shortlist (0.33
at 3,000 candidates, 0.39-0.48 at 10,000, 0.58 at 50,000) equals the final recall, so the alignment stage ranks what it
receives correctly and the embedding shortlist is the bottleneck (Extended Data Table 11c). Taking the union with Foldseek-GPU's
prefilter candidates lifts the ceiling to 0.83 and precision at 1,000 to 0.80, the highest of all methods, but it needs
Foldseek's database. Part of the apparent loss at scale consists of true but unlabelled homologs among the distractors
(Extended Data Table 6).

**Benchmarks of the competitors.** On SCOPe40 test folds (Table 3) and against the official Foldseek-GPU on SCOPe40 and
CATH S40 (Table 4; CATH in Extended Data Table 2), the default mode is more accurate at similar time per query. Calibrated
false-discovery rates (Extended Data Table 7), the three modes (Extended Data Table 8) and the database size per component
(Fig. 2) complete the tool. Development figures, CPU timings and the 0p comparisons are in Supplementary Figs. 1-3 and
Supplementary Tables 1-7.""")
DISCUSSION = md("""## Discussion

- The minimal store makes a billion-entry search fit one GPU; it does not make it more accurate. At 7.5 M entries our lists
  are less precise at depth 1,000 than Foldseek-GPU's most sensitive setting and zerop v2, and we do not claim higher accuracy
  at scale.
- The gap is set by the embedding shortlist, not by the alignment (Extended Data Table 11c). A supervised linear metric (WCCN,
  fitted on development folds) raises the shortlist ceiling at the same bytes (0.39 to 0.48 at 10,000 candidates) and is
  being scored in the timed configuration (E2w); a structure-aware first stage is the main open problem.
- Baseline database sizes are measured file sizes of the shipped formats; Foldseek cannot drop its C-alpha file without
  changing its results (Extended Data Table 10).
- 1 B figures are extrapolations from 0.5-7.5 M (time) and from a synthetic scan (memory); only the first stage was run at 1 B.
- Accuracy depends on the truth: the baselines rank longer targets (median target/query length about 1.9 vs 1.1 for ours), so
  under a target-normalised TM-score our lists gain on both baselines (Extended Data Table 9a).
- Query expansion (averaging the query with its top database codes) did not help (+0.005 recall) and is not used.""")

def structure(paper, supp):
    main, ed, si = {}, {}, {}
    head = []; methods = []
    for b in blocks(paper):
        t = title(b)
        hit = next((x for x in MAP if t.startswith(x[0] + " ") or t == x[0]), None)
        if hit is None:
            if t.startswith("Methods"): methods = b
            elif t.startswith(("Abstract", "Introduction", "Discussion")): pass
            else: head += b
            continue
        old, part, new, k = hit
        b[0].source = b[0].source.replace("## Results\n\n", "", 1).replace("### " + old, "### " + new, 1)
        {"main": main, "ed": ed, "si": si}[part][k] = b
    ed[9] = [md("### Extended Data Table 9. Robustness of the accuracy comparison: truth definition and neighbour recall\n\n"
                "(a) Precision@1000 under query-, shorter-chain-, target-normalised and "
                "coverage-aware TM-score >= 0.5, and the target/query length ratio of each method's top 1,000. (b) Recall of "
                "the 100 nearest neighbours by TM-align among a pool of the exhaustive 0p top 5,000 and Foldseek exhaustive "
                "top 1,000; the truth has a fixed size, so recall is comparable across N."), NM_ROBUST]
    ed[10] = [md("### Extended Data Table 10. Held-out queries at 7.5 M, the timed configuration, the Foldseek-GPU ladder and a 1 B scan\n\n"
                 "Held-out query set B (a), Foldseek-GPU ms/query at 0.5-7.5 M (b) and the measured 32 B scan up to 1 B entries (c)."), NM_HELD]
    ed[11] = [md("### Extended Data Table 11. The timed configuration, neighbour recall and the Stage-1 ceiling at 7.5 M\n\n"
                 "(a) Precision of exactly the configuration that is timed; (b) recall of the 100 nearest TM-align neighbours; "
                 "(c) share of that truth inside each Stage-1 shortlist."), NM_TIMED]
    out_main = [head[0], head[1], ABSTRACT, INTRO, RESULTS] + [c for k in sorted(main) for c in main[k]] + [DISCUSSION] + methods
    head[0].source = ("# A billion protein structures on one GPU: store minimal, recompute on the GPU (working title)\n\n"
                      "*Nature Methods layout: main text with 6 display items, Extended Data Tables 1-11 (`extended_data.html`), "
                      "Supplementary Information (`supplement.html`). Every number is computed in a code cell from `paper/data`.*")
    out_ed = [md("# Extended Data\n\n*Built from `paper/data/*.csv` and the review run records. Cited from the main text.*"), head[1]] + \
             [c for k in sorted(ed) for c in ed[k]]
    sblocks = blocks(supp); seen4 = 0
    for b in sblocks:
        s = b[0].source
        if s.startswith("## Table S4."):
            seen4 += 1
            if seen4 == 2: s = s.replace("## Table S4.", "## Supplementary Table 5.", 1)
        b[0].source = re.sub(r"^## Table S(\d)\.", r"## Supplementary Table \1.", s)
    out_si = [c for b in sblocks for c in b] + [c for k in sorted(si) for c in si[k]] + \
             [c for b in blocks(head[2:]) for c in b]
    out_si += [md("## Supplementary Table 8. Cascaded first stage and query expansion at 7.5 M (X2)\n\n"
                  "SCOPe40 TEST queries (7,814) against 7.5 M AFDB entries; recall of family, superfamily and fold members in the "
                  "first-stage top 1,000 / 10,000. A short code scans the whole database and keeps 1-3 % for the 32-byte code; "
                  "qe5 averages the query with its top 5 database codes (T chosen on DEV)."), SI_X2]
    for c in out_main + out_ed + out_si:
        if c.cell_type == "markdown" and not c.source.startswith("### Extended Data Table 9") and "\x00" not in c.source:
            hdr, _, rest = c.source.partition("\n")
            c.source = hdr + ("\n" + reref(rest) if rest else "")
    return out_main, out_ed, out_si
