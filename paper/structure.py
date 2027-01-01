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
pd.set_option('display.max_colwidth', None, 'display.width', 200)
def nm(name, title, pending=''):
    show(title); f = 'data/' + name
    if os.path.exists(f): display(pd.read_csv(f).fillna(''))
    else: show('*Pending: ' + pending + '.*')''')

def tab(f, title, pending=""): return code(f"nm({f!r}, {title!r}, {pending!r})")

ABSTRACT = md("""## Abstract

*Draft, 2027-01-01. All numbers are computed from the run records.*

Databases of predicted protein structures approach a billion entries, and the tools that search them store 9 to 18 bytes per residue, or 2.4 to 4.7 terabytes for a billion structures. We asked which of these bytes a search needs, on 7.5 million AlphaFold models. Candidates can be found and aligned with two letters per residue, the amino acid and a structural letter. Coordinates are needed only to rank them, and very coarse ones are enough: a trace of 0.73 bytes per residue finds 73.7 % of the 100 nearest neighbours of a query in the first 100 hits, against 74.0 % with the original coordinates, and even an error of 1 Å leaves the precision among 1,000 hits unchanged. Letters and trace take 1.56 bytes per residue, 5.8 times less than Foldseek-GPU. Ranking by TM-score, this search finds more of the structures with the highest TM-scores in the first 100 hits than Foldseek-GPU and zerop v2, which rank by other scores (73 against 54 and 53 %). This holds for queries that were not used to choose any setting, and precision is also higher among 43 million structures. The gain is in similar overall shape. It disappears when neighbours are defined by a local score over Foldseek's own alignments, and for distant relatives zerop v2, whose database is 11.5 times larger, remains the better tool.""")

INTRO = md("""## Introduction

The AlphaFold database holds 214 million models[@afdb] and the ESM atlas over 600 million[@esmatlas]. At this scale the size of a database decides who can search it. Foldseek[@foldseek], with its GPU version[@mmgpu], and zerop v2[@zerop2] store coordinates, sequences, structural strings or vectors, and a search index for each entry. For a billion structures with an average length of 262 residues this amounts to 2.4 TB for Foldseek-GPU and 4.7 TB for zerop v2.

It is not obvious that a search needs all of this. Foldseek aligns strings of 3Di letters, which describe the local shape around each residue, and uses coordinates only to rescore the result. Coordinates of predicted models also carry more digits than they have meaning, and Foldcomp[@foldcomp] has shown that they compress well for storage. SARST2[@sarst2] and Reseek[@reseek] also aim at fast or compact search; we did not test them. Some of the largest parts of these databases may thus add little to a search.

We therefore removed or compressed one kind of data at a time and measured what the search lost. A search has two stages with different needs: the first scans every entry and passes on a few thousand candidates, and the second aligns and ranks only these. For the first stage we compare one letter per residue with one vector per structure[@tmvec]. For the second we compare exact, coarse and no coordinates.

The answer is a search built from little data (Fig. 1a). Strings find and align the candidates. A coarse trace, unpacked only for these candidates, puts them in order by superposition. It needs the smallest database of all tools we compared, and its first hits are more often the structures most similar to the query.""")

RESULTS = md("""## Results

**Most stored bytes are coordinates or an index.** Foldseek-GPU stores 9.05 bytes per residue, and 6.13 of them are Cα coordinates (Fig. 1c, Extended Data Table 4a). zerop v2 stores 17.88 bytes, of which 10.54 are its index. We removed the coordinates of Foldseek-GPU and repeated the search of 7.5 million structures. With default settings its precision does not change. With 10,000 candidates, precision among the first 1,000 hits falls by 0.008 [0.005, 0.013], from 0.734 to 0.725 (Table 1). For the search that Foldseek performs, two thirds of its database are almost without effect. But without coordinates a hit cannot be superposed, and its similarity to the query cannot be computed in three dimensions.

**A coarse trace ranks almost as well as the original.** We compress the Cα positions with a code that predicts each atom from the previous ones and stores only the deviation. The deviation is rounded to a grid with a step of 0.45 Å, which gives an error of 0.23 Å (root mean square; Fig. 1b, Supplementary Table 4). This takes 0.73 bytes per residue instead of 6.13. Together with compressed amino acids (0.50), 3Di letters (0.30), and names and offsets (0.03), an entry takes 1.56 bytes per residue, or 0.41 TB for a billion structures. That is 5.8 times less than Foldseek-GPU, 1.9 times less than Foldseek-GPU without coordinates and 11.5 times less than zerop v2. Part of this comes from compressing the strings, which Foldseek does not do; its coordinate-free form would need about 0.85 bytes per residue if it were compressed in the same way.

How coarse may the trace be? We coded the 2.8 million structures that are a candidate of any query again with steps from 0.3 to 2.0 Å and repeated the ranking (Fig. 2, Extended Data Table 4b). Precision among the first 1,000 hits does not change at any step. Even the coarsest trace, with an error of 0.97 Å and 0.39 bytes per residue, gives 0.780, against 0.781 with the original coordinates (difference -0.0004 [-0.0011, 0.0001]), and the second set of queries gives the same result. The first 100 hits are more sensitive. The share of the 100 nearest neighbours in the first 100 hits is 74.0 % with the original coordinates, 73.7 % with our trace (difference -0.3 points [-0.4, -0.2]), 72.9 % with an error of 0.49 Å and 70.2 % with 0.97 Å. With every one of these traces the ranking by TM-score finds far more of them than Foldseek-GPU with full coordinates (54 %), which ranks by another score. We kept the step of 0.45 Å, which was set before this experiment; a step of 1 Å would save another 0.20 bytes per residue at a cost of one neighbour in a hundred.

The ranking does not need the amino acids either. If the candidates are aligned by their 3Di letters alone, the order by alignment score gets worse (precision -0.014 [-0.022, -0.007]), but the order after superposition does not (+0.0001 [-0.0007, 0.0010]; Extended Data Table 5d). Amino acids are a third of our database. We keep them because they are part of what a user wants to read in a hit, and because the ranking for relatives described below uses the score of the alignment.

**Ranking in three dimensions brings the nearest structures to the top.** The first stage, which we call the 3Di scan, compares the 3Di string of the query with that of every entry, without gaps. The 10,000 best entries are aligned as strings by Foldseek's program. Our program then unpacks the trace of each, superposes it on the query with the aligned residues, and ranks the candidates by TM-score. The best 3,000 are first realigned on the superposed traces. No weight is fitted; three settings, such as this number, were chosen on the first query set.

Of the 100 structures in the database that are most similar to the query, the first 100 hits contain 73 % (Fig. 3a). For Foldseek-GPU with coordinates and the same number of candidates it is 54 %, and for zerop v2 53 %. The gain is general: the share is higher than for Foldseek-GPU for 271 of 300 queries and lower for 9 (Fig. 3b). Among the first 1,000 hits all three find about 81 %, so the difference lies in the order. Fig. 4 shows three cases, in which a structure with a TM-score of 0.88 to 0.96 to the query is among the first 62 hits here and at ranks 828 to 2,109 in the list of Foldseek-GPU.

Precision among the first 1,000 hits is 0.780, against 0.734 for Foldseek-GPU with coordinates (+0.046 [0.037, 0.057]; Extended Data Table 8) and 0.703 for zerop v2 at its default (Table 1). zerop v2 with 10,000 candidates reaches 0.794, which is not significantly different (-0.014 [-0.035, 0.005]). More expensive searches are more precise still: TM-align on the original coordinates of the candidates of Foldseek-GPU reaches 0.814, with 79 % of the nearest neighbours in the first 100 hits, and an exhaustive Foldseek search without a first stage 0.809 (Extended Data Table 5).

**The gain holds on unseen queries and at 43 million structures.** All settings were chosen on the first 300 queries. On 300 further queries, on which no setting was chosen, precision is higher than that of Foldseek-GPU with coordinates by 0.039 [0.031, 0.047] and not significantly different from zerop v2 with 10,000 candidates (-0.008 [-0.032, 0.014]; Fig. 3c, Extended Data Table 5c). The order of the first hits improves as much as before. For this set we had no exhaustive search, so we took as neighbours the 100 structures of highest TM-score among the first 1,000 hits of all tools together. The first 100 hits contain 79 % of them here, 55 % for Foldseek-GPU and 54 % for zerop v2 with as many candidates, and our share is higher than that of Foldseek-GPU for 295 of 300 queries. (The same rule gives 77, 54 and 55 % for the first set, so it favours our ranking by a few points; Extended Data Table 5e.)

We then searched the 43 million AFDB50 entries whose coordinates we had. Precision is 0.895 against 0.874 for Foldseek's ranking with coordinates, and 0.914 against 0.894 for the second set of queries (+0.020 [0.014, 0.028] and +0.020 [0.013, 0.028]; Extended Data Table 10). The lead is about half of that at 7.5 million, where all tools find fewer similar structures. We did not measure nearest neighbours at this size, and zerop v2 could not be run.

**Similar shape is not the same as common ancestry.** Our score and the reference are both TM-scores normalised by the query, so part of the gain is agreement in definition. Other measures show its limits. If a neighbour is defined by LDDT[@lddt], a local score, the result depends on the alignment that is scored. Over the alignments of TM-align, the first 100 hits contain 69 % of the neighbours here and 57 % for Foldseek-GPU with as many candidates (+0.122 [0.109, 0.135]). Over Foldseek's own alignments of 3Di and amino acid letters it is 59 against 61 % (-0.020 [-0.031, -0.010]; Extended Data Table 6c). The advantage is thus one of superposition: our first hits are the structures that fit best as rigid bodies, and not those with the best local match of letters.

The hits also differ in kind. First, the hits are long, 2.2 times the length of the query in the median. They contain the shape of the query, often as one domain of several. If the TM-score is normalised by the hit, precision is lower than for Foldseek-GPU (0.25 against 0.29; Extended Data Table 6). Second, members of the query's SCOPe superfamily from other families are found slightly less often in the first 1,000 hits than with Foldseek-GPU (difference -0.019 [-0.036, -0.006]), and the same is true at 43 million entries (0.037 against 0.059).

For relatives we therefore use a second ranking of the same candidates at no extra cost: the score of the string alignment, multiplied by the TM-score and by the square root of the length ratio of query and hit. It has no fitted weight, but we chose its form on SCOPe development folds after seeing the results above. On SCOPe40 test folds its ROC5, the share of the true relatives ranked before the fifth false hit, is 0.911, 0.640 and 0.186 for family, superfamily and fold, higher than for Foldseek-GPU at every level (Extended Data Table 2; CATH: Extended Data Table 3; differences: Extended Data Table 9). At 7.5 million structures it has the precision of Foldseek-GPU and finds 22 % of the superfamily members instead of 18 %. zerop v2, which starts from a vector, is clearly better at this. It finds 59 % with its default settings and 36 % with 10,000 candidates, and with 10,000 candidates it is also ahead on SCOPe40 and CATH, for superfamilies (0.686 against 0.640 on SCOPe40), for folds (by 0.029 [0.012, 0.050]) and by less for families (0.009 [0.002, 0.017]).

**One vector per structure is too little for the first stage.** An index could be much smaller if each structure were one vector and not a string: 32 instead of 264 bytes per entry. On small domain databases this works. A search of SCOPe40 that starts from a vector comes close to zerop v2 and is better than Foldseek-GPU (Extended Data Table 2).

Among 7.5 million full-length models it fails. The 10,000 entries with the most similar vectors contain 39 % of the 100 nearest neighbours of a query, and 48 % with a similarity measure trained on SCOPe superfamilies, whereas the 3Di scan keeps 82 % (Fig. 5a). Shorter codes as a first filter, or a query averaged with its best hits, did not improve the recall of SCOPe relatives either (Supplementary Note 4, Supplementary Table 6). The best 1,000 entries of the scan contain more neighbours than the best 50,000 of any single vector per chain. What is missing after the first stage cannot be recovered by the second. A likely reason is that a vector describes a whole chain, while many neighbours share only a part with the query. Adding a vector for every structural domain raises the share to 66 % (Fig. 5b). Averaging over domains thus explains much of the loss, but not all. For superfamily members the order is reversed: the vector finds 44 % of them, and searches from the 3Di scan 14 to 22 % (Extended Data Table 6).

**Time.** With one A40 GPU and 16 CPU threads, a query takes 0.23 s in a batch of 300. About half is the scan and the string alignment, and the rest is unpacking, superposition and output on the CPU. Foldseek-GPU takes 0.21 s with as many candidates, and zerop v2 0.84 s, of which the loading of its database is about 0.04 s; if the unpacking of our strings at the start of a session (27 s) is charged to the same batch, our time is 0.32 s. Alignment and ranking depend on the number of candidates, and only the scan grows with the database. Measured up to 150 million entries on one GPU, it extrapolates to about 8.5 s per query for a billion, and the ranking would add 0.1 s (Extended Data Table 7). The strings of a billion entries fill 264 GB of GPU memory. A patch that packs them into 5 bits per letter returns the same candidates and needs 165 GB.""")

DISCUSSION = md("""## Discussion

A structure search needs the letters of every entry and the coordinates of a few. The letters decide which structures are looked at, and here every residue counts, because a summary of the whole chain loses most of the neighbours. Coordinates decide the order of the hits, and for this a coarse trace is almost as good as the original. It is stored for everything but read only for the candidates.

The practical consequence is that good first hits do not need a large database. Tools that drop coordinates to save space lose the ability to superpose, and tools that keep them in full spend most of their disk space on digits that do not change the ranking. At 0.73 bytes per residue the trace costs less than the uncompressed sequence. A billion structures would take 0.41 TB, which fits on one drive.

All parts except the codec exist. The scan and the string alignment are those of Foldseek, and the superposition and the realignment follow TM-align. New is how little of the coordinates is needed, and that this little is enough to superpose and rank every candidate.

Limits:

- *No search of a billion entries was run.* The largest database searched has 43 million entries. Sizes scale linearly; times at a billion are extrapolated and accuracy there is unknown.
- *Memory is not reduced.* The strings are unpacked when a session starts, one byte per residue each for 3Di (on the GPU) and amino acids (in host memory), 264 GB of each for a billion entries. Unpacking took 27 s for 7.5 million entries and would take about one hour for a billion.
- *Score and reference are both TM-scores.* With a local reference over Foldseek's alignments the gain in neighbours disappears. The main ranking is better at finding similar shapes and not at finding relatives. Where relatives matter, zerop v2 with 10,000 candidates is more accurate on every benchmark we ran.
- *The unseen queries* were used first for the comparison in Extended Data Table 5c and later again for Fig. 2 and Extended Data Tables 4b, 5d, 5e and 10, but never to choose a setting. They share folds with the first set. All queries are SCOPe domains from test folds. Of the 300 further queries, 193 have a fold and 155 a superfamily that also occurs in the first set, so they test new queries and not new folds.
- *The reference neighbours* come from a pool of two exhaustive searches (zerop and Foldseek). A neighbour that both miss is not counted, and the pool favours the 3Di string. Other definitions of a neighbour are in Extended Data Table 6.
- *Time was measured on a shared machine.* No other program used the GPU, but the CPUs carried other work. Times at 43 million entries were taken under heavy load and are not compared.
- *At 43 million entries* the list of Foldseek-GPU with coordinates was made by realigning the candidates of our scan on the CPU, and the entries are the first 65 % of the archive, not a random sample.
- *The size of Foldseek-GPU is not optimised.* Compressed strings and names would shrink it, with or without coordinates.
- *Fitted parts.* The codec is fitted on AlphaFold entries outside the benchmark, and the 3Di alphabet comes from Foldseek (Supplementary Note 2).""")

METHODS = md("""## Methods

**Database.** 7,503,768 entries (1.97 billion residues) of the AlphaFold database: a 6 % sample of AFDB50, drawn by a hash of the accession, and the available representatives of the AFDB clusters[@clusters]. The SCOPe40 domains are added to it as known relatives. Sizes are file sizes of all files a search opens, except that the codes and vectors of the embedding are counted by their length. For Foldseek-GPU we count the padded 3Di copy that its server loads into GPU memory, and not the original 3Di string, which the GPU search does not open. Foldseek-GPU without C-alpha is the same database without its coordinate files. Its size after compression is an estimate: 0.52 bytes per residue for amino acids (4.17 bits, their entropy without context), and our values for 3Di strings, names and offsets. The index of zerop v2 was held in GPU memory in our runs; the program can also stream it. Terabytes at a billion entries are bytes per residue times 262 billion residues.

**Compressed strings and start of a search.** The 3Di strings are compressed with zstd in blocks of 16.8 million residues; amino acids are part of the coordinate code. At the start of a session a loader unpacks both into memory in the form that Foldseek's GPU search opens. It orders the entries by length, as Foldseek does, so no further index is stored. Its output was compared with Foldseek's own database entry by entry: all 3Di strings are identical, and 8,161 of 1.97 billion amino acid letters differ (unknown or masked residues). With the loaded database and the candidates of the scan, alignment and ranking gave the same result as with Foldseek's files in 299,990 of 300,000 lines; the others differ in the third decimal of the score or by one hit.

**Coordinate codec.** Each C-alpha atom is predicted in the local frame of the three previously decoded atoms. Its direction is rounded to a cell of a near-equal-area grid on a sphere of radius 3.8 Å, and its
distance to a separate step; both have a step size of 0.45 Å. Because prediction uses decoded atoms, errors do not accumulate. The encoder keeps eight partial solutions and minimises squared error plus bit cost.
Cells are entropy-coded with the two previous cells as context, and amino acids with the decoded virtual dihedral angles as context. Decoding uses integers only and gives identical results on CPU and GPU. Coordinates
are stored up to rotation and translation.

**Size of the trace against accuracy.** The codec was fitted at steps of 0.3, 0.45, 0.6, 1.0, 1.5 and 2.0 Å on the same training entries. For each step and for the original coordinates, all candidates of both query sets were encoded, decoded, superposed and ranked with the same program, settings and string alignments; only the coordinates differ. This experiment used the prototype of the ranking program, which reads alignments as text; it finds 73.7 % of the nearest neighbours where the final program finds 73.4 %. The steps and the measures were fixed before the results were computed.

**Nearest neighbours by LDDT.** As a reference that is not a TM-score, we computed for every structure of the pool the LDDT[@lddt] of its alignment with the query, by TM-align and by Foldseek, multiplied by the aligned share of the query, and took the best 100 by this value.

**Embedding.** The vector of a structure joins the 512 dimensions of the zerop v1 vector[@zerop2] and 256 dimensions of a count vector of 3Di 3-mers (smoothed with the 3Di substitution
matrix, square root, projection fitted on development folds; weight 0.5). Half of the mean similarity of an entry to its nearest neighbours in the database is subtracted from its scores, a correction for entries that are close to everything[@csls].
Vectors are compressed to 256 bits by iterative quantization[@itq] and scanned; the best 30,000 entries are reranked with 256-byte vectors. "Supervised" adds within-class covariance normalisation[@wccn]
fitted on the superfamilies of the development folds.
For domain vectors, chains were cut where the fewest Cα contacts (below 10 Å) connect the two parts[@pdp], with a threshold at which 10 % of the single domains of the development folds are cut. Parts have at least 40 residues. A chain is scored by the best of its vector and those of its domains. As a control, the same number of pieces of equal length was used.

**Packed 3Di strings on the GPU.** A patch to the scan library of Foldseek stores the letters as a stream of 5 bits each. On 7.5 million entries the lists of all 300 queries are identical to those of the unpatched program, and GPU memory falls from 2,289 to 1,581 MiB.

**Search.** Candidates are the best 10,000 entries of the ungapped GPU prefilter of Foldseek[@foldseek,mmgpu] with default scoring. They are aligned by Foldseek's local alignment of 3Di and amino acid letters. For each hit the C-alpha trace is decoded, and the aligned residue pairs are superposed so that the TM-score[@tmscore] with the length of the query is maximal. We use that the maximum of the sum of 1/(1+d²/d0²) is a fixed point of a least-squares superposition with weights 1/(1+d²/d0²)², and iterate
from the superposition of all pairs, for up to 12 rounds. The 3,000 hits with the highest score are realigned: a global alignment on 1/(1+d²/d0²) between all residues, with a gap opening penalty of 0.6 and no extension penalty as in TM-align[@tmalign], followed by the same superposition, for up to two rounds. Hits are sorted by the resulting TM-score. The numbers 3,000 and two and the single start were chosen on the queries of Table 1. The family ranking sorts the same hits by b · t · √(Lq/Lt), with b the bit score of the string alignment, t the TM-score and Lq and Lt the lengths of query and hit. On the SCOPe development folds it had the highest mean ROC5 of the three levels among t, bt, t√(Lq/Lt), b·t·√(Lq/Lt), and the two products with Lq/max(Lq, Lt).
The program is written in C++ for CPUs, with an optional decoder for the GPU. The query uses its original coordinates.

**Alignment with features.** This applies to rows with an embedding or with feature alignment. Candidates are decoded and their features computed. They are aligned to the query by local alignment[@sw] with affine gaps[@gotoh] on the scores of zerop (feature cosine and 1.4 times BLOSUM62[@blosum]; gap open 21, extend 2.1). The score, divided by the square root of
the shorter length, selects the candidates that are superposed and rescored by TM-score[@tmscore]: 1,000 of 3,000, or 3,000 of 10,000.

**Settings of the other tools.** Foldseek-GPU: default (1,000 candidates); `-e inf`, which reports hits without a limit on the E-value; and `--max-seqs 10000 -e inf`, which also aligns 10,000 candidates. Without C-alpha files the same program and settings are used; it reports that coordinates are missing and ranks by its string alignment score. zerop v2: diagonal GPU prefilter, 1,000 candidates (default) or 10,000, rescoring in 3D.

**Benchmarks.** Our reruns of zerop and Foldseek are compared with published values in Extended Data Table 1. SCOPe40 2.01[@scope]: 11,202 domains with complete backbones. Folds were split at random into development (392 folds, 3,388 domains) and test (802 folds, 7,814 domains). Everything that is fitted on SCOPe uses development
folds only. CATH 4.2 S40[@cath]: 1,000 random queries against 30,744 domains. On both sets our search used 10,000 candidates, the codec fitted on AlphaFold entries, and the CPU version of the ungapped scan. On SCOPe40 this is nearly every target, so Foldseek-GPU with all targets is the matching comparison; zerop v2 (commit b369db8) used 1,000 candidates, its default, and 10,000. Pairwise alignment: HOMSTRAD[@homstrad], MALIDUP[@malidup] and MALISAM[@malisam] (Supplementary Table 2).

**Accuracy on domains.** ROC5 is the share of true positives ranked before the fifth false positive, averaged over queries. Positives are members of the same family; of the same
superfamily but another family; and of the same fold but another superfamily. False positives have another fold (SCOPe) or topology (CATH).

**Accuracy at 7.5 million entries.** The queries are 300 SCOPe40 domains from test folds. Precision at depth k is the share of the first k results with a TM-score of at least 0.5, normalised by the
query length and computed by TM-align; missing results count as wrong. The 100 nearest neighbours of a query are the entries with the highest TM-scores in a pool made of the best 5,000 entries of an exhaustive zerop search and
the best 1,000 of an exhaustive Foldseek search. No setting was chosen on a second, disjoint set of 300 queries. Its nearest neighbours are the 100 entries of highest TM-score among the first 1,000 hits of five searches together: this work, Foldseek-GPU and zerop v2, the latter two each with their default and with 10,000 candidates.

**Search of 43 million entries.** The database holds 43,465,746 AFDB50 entries, the first 65 % of the archive, with the SCOPe40 domains added. The scan and the string alignment are Foldseek's, and the ranking is the same as at 7.5 million. The list of Foldseek-GPU with C-alpha was computed by realigning the same candidates with Foldseek on the CPU, because the coordinates of all entries were not kept. Precision is computed by TM-align as above.

**Statistics.** Intervals are 95 % intervals from 10,000 bootstrap samples of whole folds or topologies of the queries. Differences are paired by query. No correction for multiple
comparisons was made.

**Time.** Wall time for a batch of 300 queries on one NVIDIA A40 with an AMD EPYC 7643 host, divided by 300. The time of our search is that of one command that runs Foldseek's search without C-alpha and then our ranking program, which includes opening the database and writing the result, with 16 threads each (median of three repeats). The GPU server holds the unpacked strings; unpacking them at the start of a session is not included. Times of the rows with an embedding or feature alignment are sums of separately measured stages, with up to 50 CPU threads. Decoding is the best of three runs; features and alignment were run once. Times of Foldseek-GPU are wall times of the whole
command with a running GPU server and 16 threads, median of three repeats without another process on the GPU. With coordinates they come from an earlier day; repeats on the day of the coordinate-free runs, when the CPUs were busier, gave 100 ms (default) and 230 ms (10,000 candidates). We report the lower values. The time of zerop v2 is the wall time of its search command. For the 3Di scan with feature alignment, every stage was measured on its own candidates. Programs and hardware are described in Supplementary Note 1 and Supplementary Table 1.""")
AVAIL = md("""## Data and code availability

*To be completed before submission: repository and archive DOI, accession list of the 7.5 million entries, query sets and result lists.* The structures are from the AlphaFold database, SCOPe and CATH, which are public.""")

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
N = [('fs_gpu_tmr_dp3k_all', 'this work'), ('fs_gpu_tmr_family_all', 'this work, family ranking'), ('e2_75M:dump50k.2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all_K3000_swn', 'embedding, 3,000 candidates'), ('e2_75M:dump50k.2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004@all_K10000_swn_r3d3000', 'embedding, 10,000 candidates'), ('e15_75M:dump50k.gp10k@all_K10000_swn_r3d3000', '3Di scan with feature alignment, 10,000 candidates'),
     ('fs_gpu_noca_ms10keinf_all', 'Foldseek-GPU without C-alpha, --max-seqs 10000 -e inf'), ('fs_gpu_default_all', 'Foldseek-GPU, default'), ('fs_gpu_ms10keinf_all', 'Foldseek-GPU, --max-seqs 10000 -e inf'), ('v2_diag_r3d_all', 'zerop v2, GPU + 3D')]
r = [[n] + [round(e8[k][c], 3) for c in ('P@1000_query', 'P@1000_shorter', 'P@1000_target', 'P@1000_cov')] + [round(e8[k]['ratio_median'], 2)] for k, n in N if k in e8]
if r: pd.DataFrame(r, columns=['method', 'query', 'shorter chain', 'target', 'shorter chain, similar length', 'hit length / query length, median']).to_csv('data/nm_truths.csv', index=False)
nm('nm_truths.csv', '(a)'); nm('nm_scope_scale.csv', '(b) Foldseek rows are from the first run of the benchmark, without -e inf.')""")
HELD = code(r"""show('(b) Feature computation for the candidates of a query, by batch size. Queries of a batch share candidates.')
nm('nm_features.csv', ''); nm('nm_fs_ladder.csv', '(c) Foldseek-GPU at different database sizes, whole command, median of three repeats.')
try: d = pd.DataFrame(json.load(open('/home/noahh/frontier_testbed/zerop_master/e_review/nm/e6/s3_scan32.json'))).T[['N', 'B', 'mode', 'ms_per_query']]; d.columns = ['entries', 'queries per batch', 'where', 'ms/query']; d['where'] = d['where'].map({'device': 'GPU memory', 'host_stream_pinned': 'streamed from host'}); d['entries'] = [f'{int(x):,}' for x in d['entries']]; d['ms/query'] = [round(float(x), 1) for x in d['ms/query']]; d.reset_index(drop=True).to_csv('data/nm_scan32.csv', index=False)
except FileNotFoundError: pass
nm('nm_scan32.csv', '(d) Scan of synthetic 32-byte codes on one A40.'); nm('nm_scan_ladder.csv', '(e) Ungapped 3Di scan on one A40 by database size: the 7.5 million entries repeated 1 to 20 times, 300 queries, median of three repeats.')""")


def number(cells, title="## References"):
    x = refs.number([(c.cell_type, c.source) for c in cells], title)
    return [(md if k in ("markdown", "md") else code)(s) for k, s in x]


def fig(k, name): return [code(f"import typeset; from IPython.display import HTML\nHTML('<h3>{k}</h3>' + typeset.{name}() + typeset.N.inline(typeset.LEGENDS[{k!r}]))")]


def structure():
    main = [md("# A coarse trace is enough to rank the hits of a protein structure search\n\n*Main text with 6 display items; Extended Data: `extended_data.html`; Supplementary Information: `supplement.html`.*"), SETUP, NM_LOAD, ABSTRACT, INTRO, RESULTS,
            *fig("Fig. 1", "fig_concept"), tab("nm_main_short.csv", "### Table 1. Size, time and accuracy at 7.5 million AlphaFold entries"), *fig("Fig. 2", "fig_rate"), *fig("Fig. 3", "fig_accuracy"), *fig("Fig. 4", "fig_examples"), *fig("Fig. 5", "fig_firststage"), DISCUSSION, METHODS, AVAIL]
    ed = [md("# Extended Data\n\n*Cited from the main text.*"), SETUP, NM_LOAD, PUBL,
          tab("nm_scope.csv", "### Extended Data Table 2. Accuracy on SCOPe40 test folds\n\nROC5 with 95 % intervals, 7,814 queries. The rows with a vector as first stage use 1,000 candidates. The interval of the row with lossy coordinates was not computed. Paired differences: Extended Data Table 9."),
          tab("nm_cath.csv", "### Extended Data Table 3. Accuracy on CATH S40\n\nROC5 with 95 % intervals, 1,000 queries. All settings were chosen on SCOPe or at 7.5 million entries. Paired differences: Extended Data Table 9."),
          tab("nm_bytes.csv", "### Extended Data Table 4. Size of the database and of the trace\n\n(a) Bytes per residue by component."), tab("nm_rate_curve.csv", "(b) Accuracy with traces of different size."),
          tab("nm_lossy.csv", "(c) Alignment with the features of zerop, computed from lossy or exact coordinates. Same shortlist of 3,000 candidates (32-byte codes, rerank with uncompressed vectors), all rescored in 3D; only the coordinates differ. 300 queries."),
          tab("nm_lists.csv", "### Extended Data Table 5. Precision and neighbours found at 7.5 million entries, all configurations\n\n(a) Result lists. TM-score normalised by the query unless marked."),
          tab("nm_ceiling.csv", "(b) Share of the 100 nearest neighbours among the entries kept by the first stage."),
          tab("nm_holdB.csv", "(c) Second set of 300 queries."), tab("nm_no_amino_acids.csv", "(d) Alignment with and without amino acids."), tab("nm_neighbours_B.csv", "(e) Nearest neighbours among the pooled hits of all tools, for both query sets."), TRUTHS, tab("nm_lddt_reference.csv", "(c) Other references for the 100 nearest neighbours."), tab("nm_time_stages.csv", "### Extended Data Table 7. Time\n\n(a) Time per stage."), HELD,
          tab("nm_diff.csv", "### Extended Data Table 8. This work minus other searches\n\n7.5 million entries, 300 queries of Table 1 and 300 held-out queries, mean paired difference with 95 % interval over folds."),
          tab("nm_domain_diff.csv", "### Extended Data Table 9. This work minus other searches on domain benchmarks\n\nPaired difference of ROC5 with 95 % interval over folds (SCOPe40) or topologies (CATH). 10,000 candidates."),
          tab("nm_af50.csv", "### Extended Data Table 10. Search at 43 million AlphaFold entries\n\n43,465,746 AFDB50 entries (the first 65 % of the archive) and the SCOPe40 domains. Set A: the 300 queries of Table 1; set B: the 300 held-out queries. Precision (P): TM-score of at least 0.5, normalised by the query. Superfamily: share of the other-family members of the query's SCOPe superfamily found. All searches align 10,000 candidates.")]
    si = supplement(md, code, SETUP, NM_LOAD, tab)
    txt = "\n".join(c.source for c in main); s_ = "\n".join(c.source for c in si); e_ = "\n".join(c.source for c in ed)
    for kind, body in (("Extended Data Table", e_), ("Supplementary Table", s_), ("Supplementary Note", s_)):   # every item cited, every citation resolved
        have = set(re.findall(r"#+ " + kind + r" (\d+)\.", body)); cited = set(re.findall(kind + r" (\d+)", txt if kind.startswith("Ext") else txt + e_ + re.sub(r"#+ .*", "", s_)))
        assert have == cited, (kind, "have", sorted(have, key=int), "cited", sorted(cited, key=int))
    return number(main), ed, number(si, "## Supplementary references")
