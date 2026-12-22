"""Nature Methods structure (rewritten 2026-12-22): main text (6 display items) -> Extended Data (10 items) -> Supplementary
Information. Takes the cell lists of make_notebooks.py, splits them into blocks at '### ' / '## ' headers, relabels them and
returns three cell lists. Main text cites Extended Data (ED) and Supplementary (SI) items by their new labels."""
import re
import nbformat as nbf
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell

# old header prefix -> (part, new label, order)
MAP = [
    ("Table 1.", "ed", "Extended Data Table 1.", 1), ("Table 14.", "ed", "Extended Data Table 2.", 2), ("Table 13.", "ed", "Extended Data Table 3.", 3),
    ("Table 2a.", "ed", "Extended Data Table 4.", 4), ("Fig. 5 / Table 12.", "ed", "Extended Data Fig. 1.", 5), ("Table 15.", "ed", "Extended Data Table 8.", 9), ("Table 2.", "ed", "Extended Data Table 9.", 10),
    ("Fig. 1.", "si", "Supplementary Fig. 1.", 1), ("Fig. 2.", "si", "Supplementary Fig. 2.", 2), ("Fig. 3.", "si", "Supplementary Fig. 3.", 3),
    ("Table 9.", "si", "Supplementary Table 6.", 6), ("Table 8.", "si", "Supplementary Table 7.", 7), ("Table 1b.", "si", "Supplementary Table 9.", 9), ("Table 12b.", "si", "Supplementary Table 10.", 10),
    ("Table 11.", "si", "Supplementary Table 11.", 11), ("Table 7.", "si", "Supplementary Table 12.", 12), ("Table 6.", "si", "Supplementary Table 13.", 13), ("Table 10.", "si", "Supplementary Table 14.", 14),
    ("Fig. 4 / Table 3.", "si", "Supplementary Table 15.", 15),
]
# in-text references of the old blocks, old -> new (longest first, placeholders avoid chains); new text cites the new labels directly
REF = [("Fig. 5 / Table 12", "Extended Data Fig. 1"), ("Fig. 4 / Table 3", "Supplementary Table 15"), ("Table 12b", "Supplementary Table 10"), ("Table 1b", "Supplementary Table 9"),
       ("Table 2a", "Extended Data Table 4"), ("Table 15", "Extended Data Table 8"), ("Table 14", "Extended Data Table 2"), ("Table 13", "Extended Data Table 3"),
       ("Table 12", "Extended Data Fig. 1"), ("Table 11", "Supplementary Table 11"), ("Table 10", "Supplementary Table 14"),
       ("Table 9", "Supplementary Table 6"), ("Table 8", "Supplementary Table 7"), ("Table 7", "Supplementary Table 12"),
       ("Table 6", "Supplementary Table 13"), ("Table 2", "Extended Data Table 9"), ("Table 1", "Extended Data Table 1"),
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

*Draft, 2026-12-22. All numbers are computed from the run records; rows marked "pending" wait for queued runs.*

Protein structure databases are growing towards a billion entries. The tools that search them store 10 to 18 bytes per residue,
so a billion structures would need 2.6 to 4.7 terabytes. We show that most of this can be recomputed at query time. A database of lossy
C-alpha traces, amino acids, 3Di strings and one 32-byte code per entry takes 1.68 bytes per residue: 0.44 terabytes for a billion
structures, six times less than Foldseek-GPU and eleven times less than zerop v2 (Table 1). Search results do not change measurably
when the lossy traces replace exact coordinates. We then ask how small the first stage of the search, which must scan every entry, can be. A
scan of the 32-byte codes takes 27 ms per query for a billion entries on one GPU, but at 7.5 million structures its shortlist contains only a third of
the 100 nearest neighbours of a query. A scan of the 3Di strings, which the small database already holds, finds 82 % (Fig. 1).
Structure databases can therefore be made small without losing accuracy, but the first stage needs information at the level of residues.
The price of the small database is time: features are recomputed for each candidate, and a query takes 0.4 to 1 s instead of
0.1 to 0.6 s.""")
INTRO = md("""## Introduction

The AlphaFold database holds 214 million models, the ESM atlas over 600 million, and metagenomic collections add more. At this scale the size of a
database decides who can search it. Foldseek and zerop v2 store coordinates, sequences, structural strings and a search index
for each entry. For a billion structures of average length 262 this amounts to 2.6 TB for Foldseek-GPU and 4.7 TB for zerop v2.

Much of this content is redundant. Structural strings and alignment features are functions of the coordinates, and coordinates of
predicted models carry more digits than the search uses. A database could store only what cannot be recomputed.

A search has two parts with different needs. The first stage scans every entry and must be small and fast. The second stage aligns a few thousand
candidates and needs coordinates, but only for those. We treat the two separately. We first measure how small the stored data can be before
the second stage loses accuracy. We then measure how much of the true neighbourhood of a query survives first stages of
different size. We compare with zerop v2 and Foldseek-GPU at several settings on 7.5 million AlphaFold entries, with a reference that
is computed by TM-align and does not depend on any tool's ranking.""")
RESULTS = md("""## Results

**A database at 1.68 bytes per residue.** We store C-alpha coordinates with a predictive codec that guarantees a step size of 0.45 Angstrom (0.23
Angstrom root-mean-square error), at 0.73 bytes per residue. Amino acids are coded with the geometry as context (0.50), 3Di strings are compressed
(0.30), and names, offsets and a 32-byte code per entry add 0.16 (Table 2). Foldseek-GPU needs 10.1 bytes per residue, 6.1 of them for coordinates;
without the coordinates its ranking changes. zerop v2 needs 17.9, of which 10.5 are its index. When the alignment stage reads the lossy
coordinates instead of the exact ones, precision at 7.5 million entries stays the same under the TM-align reference (0.939 and 0.694 at
depths 100 and 1,000) and falls by at most 0.005 under a second reference (Extended Data Table 8). On SCOPe40 test folds the compact search has ROC5 values of 0.913, 0.670 and
0.211 for family, superfamily and fold. This is close to zerop v2 (0.910, 0.662, 0.200) and higher than Foldseek-GPU (0.879, 0.573,
0.125; Extended Data Tables 2 and 4).

**A small first stage loses distant neighbours.** At 7.5 million entries the picture changes. With the 32-byte code as first stage, precision at depth 100 is similar
to that of the other tools, but the search returns only 28-34 % of the 100 nearest neighbours of a query, against 67-81 % for Foldseek-GPU and
70 % for zerop v2 (Table 1). A held-out query set gives the same order of tools (Table 3). Fig. 1 shows the cause. The shortlist of 3,000 or
10,000 candidates contains 28 % or 34 % of the neighbours, and the final lists contain the same share. The alignment stage thus
loses almost nothing; the neighbours are missing before it starts. The code is not the main reason: the uncompressed embedding
reaches 39 % at 10,000 candidates, and a supervised metric 48 %.

**Residue-level information closes the gap.** The first stage of Foldseek-GPU scans the 3Di string of every entry without gaps. Its best 1,000
entries contain 67 % of the neighbours, more than the best 50,000 of any embedding we tested, and its best 10,000 contain 82 %
(Fig. 1). Adding the embedding shortlist to it raises this only to 83 %. The embedding also works poorly as a filter in front of the 3Di
scan: keeping 1 % of the database keeps 46-61 % of the neighbours, and 10 % keeps 72-81 %, depending on the embedding. The 3Di string is already part of the
compact database, so this first stage needs no additional disk space. It needs 264 bytes per entry of GPU memory instead of 33. With exact coordinates, our
alignment stage on the union of both shortlists gives a precision of 0.80 at depth 1,000 and finds 81 % of the neighbours (Extended Data
Table 5), against 0.73 and 81 % for the most sensitive Foldseek-GPU setting. The same search on the compact database with the 3Di
scan alone is running and will complete Table 1.

**Time.** In a batch of 300 queries on one A40, a query takes 0.38 s with 3,000 candidates and 0.97 s with 10,000. Of this, 88-89 % is spent on
recomputing alignment features for the candidates (Table 4). Foldseek-GPU takes 0.08 s by default and 0.21 s in its most sensitive setting, and
zerop v2 0.56 s. At 7.5 million entries the small database is thus slower than Foldseek-GPU. The cost of recomputation depends on the number
of candidates and not on the size of the database, whereas a residue-level scan grows linearly: Foldseek-GPU needs 8-11 ms more per
additional million entries (Extended Data Table 7), which extrapolates to 8-11 s per query at a billion entries on one GPU, if
the 264 GB index fitted on it. The scan of 32-byte codes was measured up to a billion synthetic entries at 27 ms.""")
DISCUSSION = md("""## Discussion

Structure databases can be made six to eleven times smaller without a measurable loss in the alignment stage. This makes a billion-entry database fit on a
single disk. It does not by itself make the search faster or more accurate.

Our main negative result concerns the first stage. A single vector per structure is attractive because its scan is almost free, and on SCOPe domains it
matches residue-level methods. Among millions of full-length models it misses most of the nearest neighbours. Benchmarks on small
domain databases do not show this. A likely reason is that a vector describes a whole chain, while many neighbours share only one domain with the
query; we have not tested this directly.

Two regimes follow. With a residue-level first stage, a billion entries need 264 GB of GPU memory, about six 48-GB GPUs, and seconds per query.
With 32-byte codes one GPU suffices, at 0.4 s per query, for users who need close homologs near the top of the list.

Limits:

- *No search at a billion entries was run.* Sizes are measured at 7.5 million entries and scale linearly. Times at a billion are extrapolated, except
  for the scan of synthetic codes. Accuracy at a billion entries is unknown.
- *The best combination is not yet one measured system.* The 3Di scan was measured with Foldseek-GPU's program and exact coordinates.
- *Host memory.* The rerank of the embedding shortlist keeps 256 bytes per entry in host memory (256 GB at a billion entries), computed from the
  3Di strings when the database is loaded.
- *Single queries* cost more than batches: about 0.9 s instead of 0.33 s for the features of 3,000 candidates.
- *Fitted parts.* The embedding uses vectors, codes and a supervised metric fitted on SCOPe development folds. The 3Di alphabet comes from Foldseek. The 3Di
  scan has no part fitted by us.
- *The reference pool* for the 100 nearest neighbours consists of the best entries of two exhaustive searches (zerop and Foldseek), so a neighbour that both
  miss is not counted. Results under other definitions of a true neighbour are in Extended Data Table 6. They favour different tools,
  because Foldseek-GPU and zerop v2 return longer targets than the embedding does.""")
METHN = md("""## Methods

**Database.** 7,503,768 entries (1.97 billion residues) sampled from the AFDB50 clusters of the AlphaFold database. Sizes are file sizes of all
files a search needs. For Foldseek-GPU this is the standard database plus the padded 3Di copy that its server loads into GPU
memory. In zerop v2 the index is streamed to the GPU and need not be resident.

**Search configurations.** *Embedding first stage:* 32-byte binary codes of a structure vector and a 3Di 3-mer vector are scanned with a correction for hubs. The
best 30,000 entries are reranked with 256-byte vectors. The best 3,000 or 10,000 are decoded, their features are computed, and they are aligned by
Smith-Waterman; the best 1,000 or 3,000 are rescored in 3D. *3Di scan:* the first stage is Foldseek-GPU's ungapped prefilter with a list of
10,000 entries; the rest is unchanged. "Supervised" adds a linear metric fitted on the superfamilies of SCOPe development folds.

**Accuracy at 7.5 million entries.** 300 SCOPe40 domains from test folds are the queries. Precision at depth k is the share of the first k results with a
TM-score of at least 0.5, normalised by the query and computed by TM-align; missing results count as wrong. The 100 nearest neighbours of a query are the
entries with the highest TM-scores in a pool made of the best 5,000 entries of an exhaustive zerop search and the best 1,000 of an
exhaustive Foldseek search. A second, disjoint set of 300 queries was used only for the final comparison (Table 3).

**Time.** Wall time for a batch of 300 queries on one NVIDIA A40, divided by 300. Our times are sums of separately measured stages. Foldseek-GPU
times are wall times of the whole command with a running GPU server, median of three repeats.

""")
NM_LOAD = code(r'''import os
pd.set_option('display.max_colwidth', 80, 'display.width', 200)
def nm(name, title, pending=''):
    show(title); f = 'data/' + name
    if os.path.exists(f): display(pd.read_csv(f).fillna(''))
    else: show('*Pending: ' + pending + '.*')''')
FIG1 = code(r'''show('### Fig. 1. How much of the true neighbourhood survives the first stage')
import matplotlib.pyplot as plt
d = pd.read_csv('data/nm_ceiling.csv'); d.columns = ['m', 'k', 's']
S = [('3Di scan (Foldseek-GPU prefilter)', '3Di scan', '#b5541c', '-'), ('embedding, full vectors, supervised metric', 'embedding, supervised', '#1f5fa8', '-'),
     ('embedding, full vectors', 'embedding', '#6fa3dc', '-'), ('embedding, as timed (32 B codes)', 'embedding, 32-byte code', '#6fa3dc', ':')]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for key, lab, c, ls in S:
    g = d[d.m == key].sort_values('k'); ax.plot(g.k, 100 * g.s, color=c, ls=ls, marker='o', ms=3.5, lw=1.6)
    long = g.k.max() > 1e6; r = g[g.k > 7e4].iloc[0] if long else g.iloc[-1]; up = 'supervised' in lab
    ax.annotate(lab, (r.k, 100 * r.s), xytext=((-6, 7) if up else (6, -9)) if long else (6, 0), textcoords='offset points', color=c, fontsize=7.5, va='center', ha='right' if long and up else 'left')
ax.set_xscale('log'); ax.set_xlim(800, 7.5e6); ax.set_ylim(0, 100); ax.set_xlabel('entries kept by the first stage (of 7.5 million)'); ax.set_ylabel('% of the 100 nearest neighbours kept')
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); os.makedirs('figures', exist_ok=True); fig.savefig('figures/nm_fig1_first_stage.pdf'); display(fig); plt.close(fig)
show('**Fig. 1.** Share of the 100 nearest TM-align neighbours among the entries that the first stage passes on, mean over 300 queries at 7.5 million '
     'entries. This share is an upper limit for the whole search. The 32-byte curve includes the rerank with 256-byte vectors. Beyond 50,000 entries the embeddings act as a filter for a later scan. All values: Extended Data Table 5d.')''')
FIG2 = code(r'''show('### Fig. 2. Database size against accuracy')
d = pd.read_csv('data/nm_main.csv'); d.columns = ['m', 'b', 'tb', 'gpu', 'ms', 'p100', 'p1000', 'r']
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True)
COL = lambda m: '#1f5fa8' if m.startswith('this') else ('#2f8f6b' if m.startswith('Fold') else '#8a5aa8')
SH = lambda m: m.replace('this work, ', '').replace(' first stage', '').replace(' as', '').replace(' candidates', '').replace('Foldseek-GPU, ', '').replace(', GPU + 3D', '').replace('--max-seqs 10000 -e inf', 'max-seqs 10,000')
for ax, c, t in ((axs[0], 'p1000', 'precision at depth 1,000'), (axs[1], 'r', 'share of 100 nearest neighbours found')):
    for x in d[~d.m.str.endswith('GPU, -e inf')].itertuples():
        y = getattr(x, c); ax.plot(x.b, y, 'o', color=COL(x.m), ms=5); ax.annotate(SH(x.m), (x.b, y), xytext=(6, 0), textcoords='offset points', fontsize=6.5, va='center', color=COL(x.m))
    ax.set_ylabel(t); ax.set_xlabel('disk, bytes per residue'); ax.set_xlim(0, 27); ax.set_ylim(0, 1)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); fig.savefig('figures/nm_fig2_size_accuracy.pdf'); display(fig); plt.close(fig)
show('**Fig. 2.** Each point is one configuration of Table 1 (Foldseek-GPU -e inf is left out; it lies next to the default). Blue: this work. Green: Foldseek-GPU. Purple: zerop v2.')''')
T_MAIN = [code("nm('nm_main.csv', '### Table 1. Size, time and accuracy at 7.5 million AlphaFold entries\\n\\nEach row is one configuration for which size, time and accuracy were measured. Index: bytes per entry that the first stage scans; "
               "zerop v2 streams its index, the others keep it on the GPU. Time: batch of 300 queries on one A40. Precision: TM-score of at least 0.5, normalised by the query. Size at a billion entries is linear in the number of entries.')"),
          code("show('Rows still pending: 3Di scan on the compact database (zr_e15), supervised embedding as timed (zr_e2w).') if len(pd.read_csv('data/nm_main.csv')) < 8 else None")]
T_BYTES = code("nm('nm_bytes.csv', '### Table 2. Bytes per residue by component\\n\\nFile sizes at 7.5 million entries. zerop v2 stores no 3Di string. The first-stage index of Foldseek-GPU is a second, padded copy of the 3Di string.')")
T_HOLD = code("nm('nm_holdB.csv', '### Table 3. Held-out queries at 7.5 million entries\\n\\n300 further queries from test folds. No setting was chosen on them. Our row was run with exact coordinates.')")
T_TIME = code("nm('nm_time_stages.csv', '### Table 4. Where the time goes: ms per query by stage\\n\\nBatch of 300 queries, 7.5 million entries, one A40. Stages were timed separately.')")

def structure(paper, supp):
    ed, si = {}, {}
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
        {"ed": ed, "si": si}[part][k] = b
    sblocks = blocks(supp); seen4 = 0
    for b in sblocks:
        s = b[0].source
        if s.startswith("## Table S4."):
            seen4 += 1
            if seen4 == 2: s = s.replace("## Table S4.", "## Supplementary Table 5.", 1)
        b[0].source = re.sub(r"^## Table S(\d)\.", r"## Supplementary Table \1.", s)
    # old blocks: new labels in the running text, development status tags dropped (the main text states what is development data)
    for c in [c for d in (ed, si) for b in d.values() for c in b] + [c for b in sblocks for c in b] + methods:
        if c.cell_type != "markdown": continue
        c.source = re.sub(r"\*Status: (preliminary|final|measured)\b[ ,;:.]*", "*", c.source); c.source = c.source.replace("*Status: ", "*")
        c.source = c.source.replace(" (preliminary)", "")
        hdr, _, rest = c.source.partition("\n"); c.source = hdr + ("\n" + reref(rest) if rest else "")
    ed[6] = [md("### Extended Data Table 5. Precision, neighbour recall and first-stage limits at 7.5 million entries\n\n"
                "(a) Precision of the configurations of Table 1 and of the union of both first stages (exact coordinates); (b) recall of the 100 nearest TM-align neighbours; "
                "(c) share of that reference inside each shortlist."), NM_TIMED, NM_LOAD, code("nm('nm_ceiling.csv', '**(d) All values of Fig. 1**, including the embedding as a filter that keeps 1-50 % of the database')")]
    ed[7] = [md("### Extended Data Table 6. Other definitions of a true neighbour\n\n"
                "(a) Precision at 1,000 under query-, shorter-chain-, target-normalised and "
                "coverage-aware TM-score >= 0.5, and the target / query length ratio of each method's top 1,000. (b) Recall of "
                "the 100 nearest neighbours at 0.5, 5 and 7.5 million entries."), NM_ROBUST]
    ed[8] = [md("### Extended Data Table 7. Held-out queries, time against database size, and a scan of a billion codes\n\n"
                "(a) Held-out query set, all runs; (b) Foldseek-GPU at 0.5-7.5 million entries; (c) scan of 32-byte synthetic codes up to a billion entries and beyond."), NM_HELD]
    methods[0].source = methods[0].source.replace("## Methods\n", "### Methods, continued: benchmarks and engine\n", 1)
    out_main = [md("# A structure database at 1.7 bytes per residue for billion-scale search\n\n"
                   "*Nature Methods layout: main text with 6 display items, Extended Data (10 items, `extended_data.html`), Supplementary "
                   "Information (`supplement.html`). Every table is read from `paper/data`, written by `nm_tables.py` from the run records.*"),
                head[1], NM_LOAD, ABSTRACT, INTRO, RESULTS] + T_MAIN + [FIG1, T_BYTES, FIG2, T_HOLD, T_TIME, DISCUSSION, METHN] + methods
    out_ed = [md("# Extended Data\n\n*Cited from the main text. Built from `paper/data/*.csv` and the run records.*"), head[1]] + [c for k in sorted(ed) for c in ed[k]]
    out_si = [c for b in sblocks for c in b] + [c for k in sorted(si) if k < 8 for c in si[k]]
    out_si += [md("## Supplementary Table 8. Cascaded first stage and query expansion at 7.5 million entries\n\n"
                  "SCOPe40 TEST queries (7,814) against 7.5 M AFDB entries; recall of family, superfamily and fold members in the "
                  "first-stage top 1,000 / 10,000. A short code scans the whole database and keeps 1-3 % for the 32-byte code; "
                  "qe5 averages the query with its top 5 database codes (T chosen on DEV)."), SI_X2]
    out_si += [c for k in sorted(si) if k > 8 for c in si[k]]
    return out_main, out_ed, out_si
