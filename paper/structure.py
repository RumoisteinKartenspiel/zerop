"""Nature Methods structure of the search paper (rewritten 2026-12-22/23): main text (6 display items) -> Extended Data (8 tables) -> Supplementary
Information (nm_supplement.py). Text and layout live here, tables in data/nm_*.csv and data/si_*.csv (nm_tables.py), citations [@key] in refs.json."""
import re
import nbformat as nbf
import refs
from nm_supplement import supplement
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell

SETUP = code("""import json, pandas as pd, numpy as np, matplotlib.pyplot as plt
from IPython.display import Markdown, display
import style; style.apply()
def show(text): display(Markdown(text))""")
NM_LOAD = code(r'''import os
pd.set_option('display.max_colwidth', 80, 'display.width', 200)
def nm(name, title, pending=''):
    show(title); f = 'data/' + name
    if os.path.exists(f): display(pd.read_csv(f).fillna(''))
    else: show('*Pending: ' + pending + '.*')''')

def tab(f, title, pending=""): return code(f"nm({f!r}, {title!r}, {pending!r})")

ABSTRACT = md("""## Abstract

*Draft, 2026-12-22. All numbers are computed from the run records.*

Protein structure databases are growing towards a billion entries. The tools that search them store 9 to 18 bytes per residue, so a billion structures would need 2.4 to 4.7 terabytes. We show that most of this can be recomputed at query time. A database of lossy C-alpha traces, amino acids and 3Di
strings takes 1.56 bytes per residue, or 0.41 terabytes for a billion structures: 5.8 times less than Foldseek-GPU and 11.5 times less than zerop v2.
Lossy traces do not change the search results measurably. The size of the first stage of the search, which scans every entry, matters much more.
With one vector per structure, compressed to 32 bytes for the scan, the search at 7.5 million structures finds only a third of the 100 nearest neighbours
of a query by TM-score. If an ungapped scan of the 3Di strings, which the small database already holds, is used instead, it finds 79 %, against 67 to 81 % for Foldseek-GPU and
70 % for zerop v2, and precision among the first 1,000 hits is equal or higher (Table 1). The price is time: features are recomputed for each candidate, and a query takes about
2.4 s (estimated from measured stages) instead of 0.1 to 0.6 s.""")

INTRO = md("""## Introduction

The AlphaFold database holds 214 million models[@afdb], the ESM atlas over 600 million[@esmatlas], and metagenomic collections add more. At this scale the
size of a database decides who can search it. Foldseek[@foldseek] and zerop v2[@zerop2] store coordinates, sequences, structural strings or vectors, and a search index for
each entry. For a billion structures of average length 262 this amounts to 2.4 TB for the GPU version of Foldseek[@mmgpu] and 4.7 TB for zerop v2.

Much of this content is redundant. Structural strings and alignment features are functions of the coordinates, and coordinates of predicted models
carry more digits than the search uses. Foldcomp[@foldcomp] showed that whole structures can be compressed well for storage. We ask how small a database can be
that is still searched directly.

A search has two parts with different needs. The first stage scans every entry and must be small and fast. The second stage aligns a few thousand
candidates and needs coordinates, but only for those. We treat the two separately. We first measure how small the stored data can be before the second
stage loses accuracy. We then measure how much of the true neighbourhood of a query survives first stages of different size, from one vector per
structure, an embedding[@tmvec], to one letter per residue. We compare with zerop v2 and Foldseek-GPU at several settings on 7.5 million AlphaFold entries. The reference is computed with
TM-align[@tmalign].""")

RESULTS = md("""## Results

**A database at 1.56 bytes per residue.** We store C-alpha coordinates with a predictive codec that has a step size of 0.45 Å (0.23 Å root-mean-square
error, 0.94 Å at most in the 7.5 million entries; Supplementary Table 4), at 0.73 bytes per residue. Amino acids are coded with the geometry as context (0.50), 3Di strings are compressed
(0.30), and names and offsets add 0.03 (Table 2). A search that starts from one vector per structure needs 1.1 bytes more, for a 32-byte code and a 256-byte vector per entry. Foldseek-GPU needs 9.1 bytes per residue, 6.1 of them for coordinates.
zerop v2 needs 17.9, of which 10.5 are its index.

The alignment stage does not notice the difference. With the same candidates at 7.5 million entries, precision and the share of neighbours found agree to within
0.001 whether it reads the lossy or the exact coordinates (Extended Data Table 4). On SCOPe40 test folds the compact database reaches ROC5 values of 0.913, 0.670 and 0.211 for family, superfamily
and fold. These values use one vector per structure as first stage. They are close to zerop v2 (0.910, 0.662, 0.200) and higher than Foldseek-GPU (0.879, 0.573, 0.125; Extended Data Table 2). Our reruns of zerop and
Foldseek are compared with published values in Extended Data Table 1. On CATH, used for no choice, the search is level with zerop v2 and better than Foldseek-GPU (Extended Data Table 3).

**One code per structure loses most neighbours.** On domain databases a vector per structure is enough: the SCOPe40 results above use one as first stage. At 7.5
million entries this changes. Precision among the first 100 hits is still similar to that of the other tools, but the search returns only 28-34 % of the 100 nearest
neighbours of a query, against 67-81 % for Foldseek-GPU and 70 % for zerop v2 (Table 1). Fig. 1 shows the cause. The shortlist of 3,000 or 10,000 candidates contains 28 % or 34 % of the neighbours, and the
final lists contain the same share. The neighbours are missing before the alignment starts. Compression of the vector is not the main reason: the
uncompressed vector reaches 39 % at 10,000 candidates, and 48 % with a supervised metric. Cascades of shorter codes and query expansion do not help either (Supplementary Note 4,
Supplementary Table 6).

**One letter per residue recovers them.** The first stage of Foldseek-GPU slides the 3Di string of the query along the string of every entry without gaps. Its best
1,000 entries contain 67 % of the neighbours, more than the best 50,000 of any vector we tested, and its best 10,000 contain 82 % (Fig. 1). Adding
the shortlist of the vector raises this only to 83 %, although the longer list of 20,000 candidates does improve precision at depth 1,000 from 0.75 to 0.80 (Extended Data Table 5). The vector also works poorly as a filter in front of the scan: keeping 1 % of the database keeps 46-61 % of the
neighbours (Extended Data Table 5).

The 3Di string is already part of the compact database, so this first stage needs no further disk space, and the 32-byte code can be dropped. With 10,000 candidates from this scan, the search on the
compact database finds 79 % of the neighbours. Its precision at depth 1,000 is 0.745, higher than that of default Foldseek-GPU (by 0.183 [0.153, 0.220]) and of zerop v2 with its default of 1,000 candidates (by 0.042 [0.024, 0.062]). A run of zerop v2 with 10,000 candidates is queued. Foldseek-GPU with a list of 10,000 uses the same first stage and differs only in the alignment. Against it, precision is higher by
0.011 [0.007, 0.015], and 1.8 points fewer neighbours are found [0.9, 2.7] (Extended Data Table 8). The database is 5.8 times smaller. If the 10,000 hits of Foldseek-GPU are reranked with TM-align, precision rises to 0.81 and 79 % of the neighbours are among the first 100 hits (Extended Data Table 5). This uses the
program that also defines the reference, and we have not timed it. On held-out queries the values of all tools are similar to those of Table 1, but the vector is no longer ahead of default Foldseek-GPU (Table 3). The 3Di scan has not been run on them yet.

**The two first stages find different things.** The queries are SCOPe domains, and the database also contains the other SCOPe domains. The vector
returns 44 % of the members of the same superfamily among its first 1,000 hits, the 3Di scan 21 % and Foldseek-GPU 14-18 % (Extended Data Table 6). The vector prefers entries of
similar length (its hits have a median length of 1.1 times the query), while the scan also finds the domain inside longer chains (1.6 times). When the TM-score is normalised by the length of the hit, which penalises longer chains, the
vector is the more precise first stage (0.55 against 0.35 at depth 1,000). Which first stage is better thus depends on the question.

**Time.** In a batch of 300 queries on one A40 GPU, a query takes 0.38 s with 3,000 candidates from the vector and 0.97 s with 10,000. Of this, 88-89 % is spent on recomputing alignment
features for the candidates (Table 4, Extended Data Table 7). The candidates of the 3Di scan are longer
(381 residues on average instead of 233), so their features cost more: we estimate 2.4 s per query with 10,000 candidates, by scaling the measured time per residue. A direct measurement is queued. Foldseek-GPU takes 0.08 s by default and 0.21 s with a list of 10,000, and zerop v2 0.56 s. The small database is thus slower at this size. The cost of
recomputation depends on the number of candidates and not on the size of the database, whereas a scan of residues grows linearly: Foldseek-GPU needs 8-11 ms more per
additional million entries (Extended Data Table 7). This extrapolates to 8-11 s per query at a billion entries on one GPU, if its 264 GB index fitted
there. The same holds for our search with the 3Di scan, which would take about 10 s; recomputation would then be a fifth of the total. The scan of 32-byte codes was measured up to a billion synthetic entries at 27 ms.""")

DISCUSSION = md("""## Discussion

A structure database can be made six to eleven times smaller than those of current tools and still give a similar quality of search. What must be kept is a coarse C-alpha
trace, the sequence and the 3Di string. Everything else can be computed when it is needed. This makes a billion structures fit on half a terabyte.

The second result is a warning. A single vector per structure is attractive because its scan is almost free, and on small domain databases it matches methods that
compare residues. Among millions of full-length models it misses most of the nearest neighbours by TM-score. Benchmarks on SCOPe or CATH do not show this. A likely
reason is that a vector describes a whole chain, while many neighbours share only a part with the query. We have not tested this directly.

For a billion entries two regimes follow. With the 3Di scan the first stage needs 264 GB of GPU memory, about six 48-GB GPUs, and seconds per query on one of them if the string is streamed or split.
With 32-byte codes one GPU suffices, for users who need the closest hits or members of a domain family. If a rerank of 30,000 entries is still enough at that size, which we have not tested, a query takes about 0.4 s.

Limits:

- *No search at a billion entries was run.* Sizes are measured at 7.5 million entries and scale linearly. Times at a billion are extrapolated, except for the scan
  of synthetic codes. Accuracy at a billion entries is unknown.
- *The method is slower than Foldseek-GPU at 7.5 million entries*, by an estimated factor of 11 at the same number of candidates. Most of this is feature computation, which runs partly on the GPU and partly on 50 CPU threads; Foldseek-GPU used 16.
- *The 3Di scan was chosen on the 300 queries of Table 1.* The choice follows from Fig. 1, which uses the same queries. A run on held-out queries is in progress.
- *The candidates of the 3Di scan come from Foldseek-GPU's program*, not from an implementation of our own, and times are sums of separately measured stages.
- *Foldseek-GPU might do with less.* Coordinates are two thirds of its database. In a test at 0.5 million entries it returned the same hits without them, but with other scores. Without coordinates
  it would need about 2.9 bytes per residue. We are measuring its accuracy in this form.
- *Host memory.* The rerank of the vector shortlist keeps 256 bytes per entry in host memory (256 GB at a billion entries). The 3Di scan does not need it.
- *Fitted parts.* Vectors and codes are fitted on SCOPe development folds, the projection to 256-byte vectors also on 100,000 random entries of the database, the codec on AlphaFold entries outside the benchmark. The 3Di alphabet comes from Foldseek (Supplementary Note 2).
- *The reference pool* for the 100 nearest neighbours consists of the best entries of two exhaustive searches (zerop and Foldseek), so a neighbour that both miss is not counted.
  Exhaustive Foldseek contributes to the pool, which favours the 3Di string. Other definitions of a true neighbour are in Extended Data Table 6.""")

METHODS = md("""## Methods

**Database.** 7,503,768 entries (1.97 billion residues) sampled from the AFDB50 clusters[@clusters] of the AlphaFold database. The SCOPe40 domains are added to it as known relatives. Sizes are file sizes of all files a search opens, with two exceptions for this work: the compressed size of the 3Di strings was measured on 198 million residues, and codes and vectors are counted by their length. For Foldseek-GPU we count the padded 3Di copy that its server loads into GPU memory, and not the original 3Di string, which the GPU search does not open. The index of zerop v2 is
streamed to the GPU and need not be resident. Terabytes at a billion entries are bytes per residue times 262 billion residues.

**Coordinate codec.** Each C-alpha atom is predicted in the local frame of the three previously decoded atoms. Its direction is rounded to a cell of a near-equal-area grid on a sphere of radius 3.8 Å, and its
distance to a separate step; both have a step size of 0.45 Å. Because prediction uses decoded atoms, errors do not accumulate. The encoder keeps eight partial solutions and minimises squared error plus bit cost.
Cells are entropy-coded with the two previous cells as context, and amino acids with the decoded virtual dihedral angles as context. Decoding uses integers only and gives identical results on CPU and GPU. Coordinates
are stored up to rotation and translation.

**Embedding.** The vector of a structure joins the 512 dimensions of the zerop v1 vector[@zerop2] and 256 dimensions of a count vector of 3Di 3-mers (smoothed with the 3Di substitution
matrix, square root, projection fitted on development folds; weight 0.5). Half of the mean similarity of an entry to its nearest neighbours in the database is subtracted from its scores, a correction for entries that are close to everything[@csls].
Vectors are compressed to 256 bits by iterative quantization[@itq] and scanned; the best 30,000 entries are reranked with 256-byte vectors. "Supervised" adds within-class covariance normalisation[@wccn]
fitted on the superfamilies of the development folds.

**3Di scan.** Candidates are the best 10,000 entries of the ungapped GPU prefilter of Foldseek[@foldseek,mmgpu] with default scoring.

**Alignment.** Candidates are decoded and their features computed. They are aligned to the query by local alignment[@sw] with affine gaps[@gotoh] on the scores of zerop (feature cosine and 1.4 times BLOSUM62[@blosum]; gap open 21, extend 2.1). The score, divided by the square root of
the shorter length, selects the candidates that are superposed and rescored by TM-score[@tmscore]: 1,000 of 3,000, or 3,000 of 10,000.

**Settings of the other tools.** Foldseek-GPU: default (1,000 candidates); `-e inf`, which reports hits without a limit on the E-value; and `--max-seqs 10000 -e inf`, which also aligns 10,000 candidates. zerop v2: diagonal GPU prefilter, 1,000 candidates (default), rescoring in 3D.

**Benchmarks.** SCOPe40 2.01[@scope]: 11,202 domains with complete backbones. Folds were split at random into development (392 folds, 3,388 domains) and test (802 folds, 7,814 domains). Everything that is fitted on SCOPe uses development
folds only. CATH 4.2 S40[@cath]: 1,000 random queries against 30,744 domains. Pairwise alignment: HOMSTRAD[@homstrad], MALIDUP[@malidup] and MALISAM[@malisam] (Supplementary Table 2).

**Accuracy on domains.** ROC5 is the share of true positives ranked before the fifth false positive, averaged over queries. Positives are members of the same family; of the same
superfamily but another family; and of the same fold but another superfamily. False positives have another fold (SCOPe) or topology (CATH).

**Accuracy at 7.5 million entries.** The queries are 300 SCOPe40 domains from test folds. Precision at depth k is the share of the first k results with a TM-score of at least 0.5, normalised by the
query length and computed by TM-align; missing results count as wrong. The 100 nearest neighbours of a query are the entries with the highest TM-scores in a pool made of the best 5,000 entries of an exhaustive zerop search and
the best 1,000 of an exhaustive Foldseek search. A second, disjoint set of 300 queries was used only for the final comparison (Table 3).

**Statistics.** Intervals are 95 % intervals from 10,000 bootstrap samples of whole folds or topologies of the queries. Differences are paired by query. No correction for multiple
comparisons was made.

**Time.** Wall time for a batch of 300 queries on one NVIDIA A40 with an AMD EPYC 7643 host, divided by 300. Our times are sums of separately measured stages, with up to 50 CPU threads. Decoding is the best of three runs; features and alignment were run once. Times of Foldseek-GPU are wall times of the whole
command with a running GPU server and 16 threads, median of three repeats. The time of zerop v2 is the internal time of its search program. For the 3Di scan the time of Foldseek's prefilter alone is used, and until its own measurement is available, decoding and feature time are scaled from the embedding run by the number of residues of the candidates (700 against 323 million). Programs and hardware are described in Supplementary Note 1 and Supplementary Table 1.""")
AVAIL = md("""## Data and code availability

*To be completed before submission: repository and archive DOI, accession list of the 7.5 million entries, query sets and result lists.* The structures are from the AlphaFold database, SCOPe and CATH, which are public.""")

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
     'entries. This share is an upper limit for the whole search. The 32-byte curve includes the rerank with 256-byte vectors. Beyond 50,000 entries the embeddings act as a filter for a later scan. All values: Extended Data Table 5.')''')
FIG2 = code(r'''show('### Fig. 2. Database size against accuracy')
d = pd.read_csv('data/nm_main.csv'); d.columns = ['m', 'b', 'tb', 'gpu', 'ms', 'p100', 'p1000', 'r']
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True)
COL = lambda m: '#1f5fa8' if m.startswith('this') else ('#2f8f6b' if m.startswith('Fold') else '#8a5aa8')
SH = lambda m: m.replace('this work, ', '').replace(' first stage', '').replace(' as first stage', '').replace(' as', '').replace(' candidates', '').replace('Foldseek-GPU, ', '').replace(', GPU + 3D', '').replace('--max-seqs 10000 -e inf', 'max-seqs 10,000')
for ax, c, t in ((axs[0], 'p1000', 'precision at depth 1,000'), (axs[1], 'r', 'share of 100 nearest neighbours found')):
    for x in d[~d.m.str.endswith('GPU, -e inf')].itertuples():
        y = getattr(x, c); ax.plot(x.b, y, 'o', color=COL(x.m), ms=5); ax.annotate(SH(x.m), (x.b, y), xytext=(6, 0), textcoords='offset points', fontsize=6.5, va='center', color=COL(x.m))
    ax.set_ylabel(t); ax.set_xlabel('disk, bytes per residue'); ax.set_xlim(0, 27); ax.set_ylim(0, 1)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); fig.savefig('figures/nm_fig2_size_accuracy.pdf'); display(fig); plt.close(fig)
show('**Fig. 2.** Each point is one configuration of Table 1 (Foldseek-GPU -e inf is left out; it lies next to the default). Blue: this work. Green: Foldseek-GPU. Purple: zerop v2.')''')
T_MAIN = [tab("nm_main.csv", "### Table 1. Size, time and accuracy at 7.5 million AlphaFold entries\n\nEach row is one configuration for which size, time and accuracy were measured. Index: bytes per entry that the first stage scans; "
              "zerop v2 streams its index, the others keep it on the GPU. Time: batch of 300 queries on one A40; ~: estimated, see Methods. Precision (P): TM-score of at least 0.5, normalised by the query. Recall: share of the 100 nearest neighbours in the first 1,000 hits. "
              "Size at a billion entries is linear in the number of entries. Differences with intervals: Extended Data Table 8.")]
T_BYTES = tab("nm_bytes.csv", "### Table 2. Bytes per residue by component\n\nFile sizes at 7.5 million entries. The two versions of this work differ in the first stage. zerop v2 stores no 3Di string. The 3Di string of Foldseek-GPU is its first-stage index.")
T_HOLD = tab("nm_holdB.csv", "### Table 3. Held-out queries at 7.5 million entries\n\n300 further queries from test folds. No setting was chosen on them. The row with the vector as first stage was run with exact coordinates.")
T_TIME = tab("nm_time_stages.csv", "### Table 4. Where the time goes: ms per query by stage\n\nBatch of 300 queries, 7.5 million entries, one A40. Stages were timed separately. ~: decoding and feature time are scaled from the embedding run by the number of residues; the alignment time was measured while another program used the same GPU.")

PUBL = code(r"""cath = pd.read_csv('data/tab0_cath_baselines.csv'); aln = pd.read_csv('data/tab0_aln_baselines.csv'); rows = []
show('### Extended Data Table 1. Published values and our reruns\n\nPublished: zerop preprint, sections 2.2 and 2.3. Rerun: this machine, zerop v1 (71130bf) and Foldseek (d609cff), all with exhaustive search. CATH: ROC5, our own random sample of 1,000 queries, because '
     'the published sample is not available (Supplementary Note 3). Alignment benchmarks: F1 of aligned residue pairs.')
f = lambda s: f"{s.value.iloc[0]:.3f} [{s.ci_lo.iloc[0]:.3f}, {s.ci_hi.iloc[0]:.3f}]" if len(s) else ''
for m, t, lv in (('0p exhaustive 3D-rescored, +sequence (wAA=1.4)', 'zerop v1, with sequence', (.760, .190)), ('0p exhaustive 3D-rescored, structure-only (wAA=0)', 'zerop v1, structure only', (.752, .191)), ('Foldseek exhaustive 3Di+AA', 'Foldseek, 3Di and amino acids', (.712, .145))):
    for l, n, p in (('Homology', 'homologous superfamily', lv[0]), ('Topology', 'topology', lv[1])):
        rows.append(['CATH S40, ' + n, t, p, f(cath[(cath.method == m) & (cath.metric == 'ROC5_excl_' + l) & cath.benchmark.str.contains('1,000-query')])])
for b, n, z, k in (('MALIDUP-241', 'MALIDUP', .668, .592), ('MALISAM-130', 'MALISAM', .429, .314), ('HOMSTRAD-r800', 'HOMSTRAD', .870, .824)):
    for s, t, p in (('0p_swcb_aa00', 'zerop v1, structure only', z), ('fs_exh_at0', 'Foldseek, 3Di', k)):
        rows.append([n, t, p, f(aln[(aln.benchmark == b) & aln.setting.str.startswith(s) & (aln.metric == 'f1')])])
display(pd.DataFrame(rows, columns=['benchmark', 'method', 'published', 'rerun']))""")
TRUTHS = code(r"""show('### Extended Data Table 6. Other definitions of a true neighbour\n\n(a) Precision at depth 1,000 when the TM-score of at least 0.5 is normalised by the query, the shorter chain or the target, or by the shorter chain with the hit between half and twice as long as the query; and median length of the hits relative to the query. (b) Share of the members of the '
     'query\'s SCOPe superfamily (without its family) in the first 1,000 hits among 7.5 million AlphaFold entries.')
e8 = json.load(open('/home/noahh/frontier_testbed/zerop_master/e_review/nm/e8_truths.json'))['75M'] if __import__('os').path.exists('/home/noahh/frontier_testbed/zerop_master/e_review/nm/e8_truths.json') else {}
N = [('e2_75M:dump50k.2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all_K3000_swn', 'this work, embedding, 3,000 candidates'), ('e2_75M:dump50k.2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all_K10000_swn_r3d3000', 'this work, embedding, 10,000 candidates'), ('e15_75M:dump50k.gp10k@all_K10000_swn_r3d3000', 'this work, 3Di scan, 10,000 candidates'),
     ('fs_gpu_default_all', 'Foldseek-GPU, default'), ('fs_gpu_ms10keinf_all', 'Foldseek-GPU, --max-seqs 10000 -e inf'), ('v2_diag_r3d_all', 'zerop v2, GPU + 3D')]
r = [[n] + [round(e8[k][c], 3) for c in ('P@1000_query', 'P@1000_shorter', 'P@1000_target', 'P@1000_cov')] + [round(e8[k]['ratio_median'], 2)] for k, n in N if k in e8]
if r: pd.DataFrame(r, columns=['method', 'query', 'shorter chain', 'target', 'shorter chain, similar length', 'hit length / query length, median']).to_csv('data/nm_truths.csv', index=False)
nm('nm_truths.csv', '(a)'); nm('nm_scope_scale.csv', '(b) Foldseek rows are from the first run of the benchmark, without -e inf.')""")
HELD = code(r"""show('### Extended Data Table 7. Time\n\n(a) Feature computation for the candidates of a query, by batch size. Queries of a batch share candidates.')
nm('nm_features.csv', ''); nm('nm_fs_ladder.csv', '(b) Foldseek-GPU at different database sizes, whole command, median of three repeats.')
try: d = pd.DataFrame(json.load(open('/home/noahh/frontier_testbed/zerop_master/e_review/nm/e6/s3_scan32.json'))).T[['N', 'B', 'mode', 'ms_per_query']]; d.columns = ['entries', 'queries per batch', 'where', 'ms/query']; d['where'] = d['where'].map({'device': 'GPU memory', 'host_stream_pinned': 'streamed from host'}); d['entries'] = [f'{int(x):,}' for x in d['entries']]; d['ms/query'] = [round(float(x), 1) for x in d['ms/query']]; d.reset_index(drop=True).to_csv('data/nm_scan32.csv', index=False)
except FileNotFoundError: pass
nm('nm_scan32.csv', '(c) Scan of synthetic 32-byte codes on one A40.')""")


def number(cells, title="## References"):
    x = refs.number([(c.cell_type, c.source) for c in cells], title)
    return [(md if k in ("markdown", "md") else code)(s) for k, s in x]


def structure():
    main = [md("# A structure database at 1.6 bytes per residue for billion-scale search\n\n*Main text with 6 display items; Extended Data: `extended_data.html`; Supplementary Information: `supplement.html`.*"),
            SETUP, NM_LOAD, ABSTRACT, INTRO, RESULTS] + T_MAIN + [FIG1, T_BYTES, FIG2, T_HOLD, T_TIME, DISCUSSION, METHODS, AVAIL]
    ed = [md("# Extended Data\n\n*Cited from the main text.*"), SETUP, NM_LOAD, PUBL,
          tab("nm_scope.csv", "### Extended Data Table 2. Accuracy on SCOPe40 test folds\n\nROC5 with 95 % intervals, 7,814 queries. This work uses the vector as first stage with 1,000 candidates; a run with the 3Di scan is queued. The interval of the first row was not computed."),
          tab("nm_cath.csv", "### Extended Data Table 3. Accuracy on CATH S40\n\nROC5 with 95 % intervals, 1,000 queries. All settings were chosen on SCOPe. This work: vector as first stage, exact coordinates. Paired differences were not computed for all rows."),
          tab("nm_lossy.csv", "### Extended Data Table 4. Lossy against exact coordinates at 7.5 million entries\n\nSame shortlist of 3,000 candidates (32-byte codes, rerank with uncompressed vectors), all rescored in 3D; only the coordinates differ. 300 queries."),
          tab("nm_lists.csv", "### Extended Data Table 5. Precision and neighbours found at 7.5 million entries, all configurations\n\n(a) Result lists. TM-score normalised by the query unless marked."),
          tab("nm_ceiling.csv", "(b) All values of Fig. 1: share of the 100 nearest neighbours among the entries kept by the first stage."), TRUTHS, HELD,
          tab("nm_diff.csv", "### Extended Data Table 8. Search with the 3Di scan on the compact database minus other tools\n\n7.5 million entries, 300 queries, mean paired difference with 95 % interval over folds.")]
    si = supplement(md, code, SETUP, NM_LOAD, tab)
    txt = "\n".join(c.source for c in main); s_ = "\n".join(c.source for c in si); e_ = "\n".join(c.source for c in ed)
    for kind, body in (("Extended Data Table", e_), ("Supplementary Table", s_), ("Supplementary Note", s_)):   # every item cited, every citation resolved
        have = set(re.findall(r"#+ " + kind + r" (\d+)\.", body)); cited = set(re.findall(kind + r" (\d+)", txt if kind.startswith("Ext") else txt + e_ + re.sub(r"#+ .*", "", s_)))
        assert have == cited, (kind, "have", sorted(have, key=int), "cited", sorted(cited, key=int))
    return number(main), ed, number(si, "## Supplementary references")
