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

*Draft, 2027-01-01. All numbers are computed from the run records.*

Protein structure databases are growing towards a billion entries, and the tools that search them store 9 to 18 bytes per residue, or 2.4 to 4.7 terabytes for a billion structures. We measured which of these bytes a search needs, on 7.5 million AlphaFold models with TM-align as reference.
Finding and aligning candidates needs only the sequence and the string of 3Di letters: without coordinates, Foldseek-GPU loses 0.008 in precision among the first 1,000 hits. Ranking them well needs coordinates, but coarse ones are enough. We keep sequence, 3Di string and a C-alpha trace with an error of 0.23 Å in 1.56 bytes per residue, 5.8 times less than Foldseek-GPU.
Candidates are found and aligned as strings, and their traces are decoded, superposed and ranked by TM-score. On held-out queries, precision among the first 1,000 hits is 0.80, against 0.76 for Foldseek-GPU with the same number of candidates. On 43 million AlphaFold entries it is 0.91, against 0.89 for Foldseek-GPU with coordinates. zerop v2 reaches 0.80 as well when it rescores 10,000 candidates, but it stores 11.5 times more and takes 3.7 times as long. The first 100 hits contain 73 % of the 100 nearest neighbours of a query, against 54 % for Foldseek-GPU.
A second ranking that includes the string score finds more members of the same family than Foldseek-GPU at equal precision, on SCOPe, CATH and AlphaFold models, although zerop v2 finds more of them among millions of entries. A query takes 0.23 s, similar to Foldseek-GPU (0.21 to 0.24 s) with 10,000 candidates. A single vector per structure as first stage would be smaller still, but it misses two thirds of the nearest neighbours.""")

INTRO = md("""## Introduction

The AlphaFold database holds 214 million models[@afdb], the ESM atlas over 600 million[@esmatlas], and metagenomic collections add more. At this scale the
size of a database decides who can search it. Foldseek[@foldseek] and zerop v2[@zerop2] store coordinates, sequences, structural strings or vectors, and a search index for
each entry. For a billion structures of average length 262 this amounts to 2.4 TB for the GPU version of Foldseek[@mmgpu] and 4.7 TB for zerop v2.

It is not obvious that a search needs all of this. Structural strings and alignment features are functions of the coordinates, so they could be recomputed. Coordinates of predicted models carry more digits than a search uses, and
Foldcomp[@foldcomp] showed that whole structures can be compressed well for storage. In the other direction, a tool that aligns structural strings may not need the coordinates at all.

We therefore ask what each stored byte contributes to the result. A search has two parts with different needs. The first stage scans every entry and passes on a few thousand candidates. The second stage aligns and ranks only those. We remove or compress one kind of data at a time and
measure precision, the share of the true neighbours that is found, and time. For the first stage we compare one letter per residue with one vector per structure, an embedding[@tmvec]. For the second we compare full, coarse and no coordinates. The reference is computed with TM-align[@tmalign] on 7.5 million AlphaFold entries. From the result we build a search that keeps only what is needed.

The closest competitor of a small database is Foldseek-GPU without its coordinates, a form that the program accepts but that, to our knowledge, has not been evaluated at this scale. We use it as the main comparison, next to Foldseek-GPU as distributed and zerop v2.""")

RESULTS = md("""## Results

**Coordinates are two thirds of Foldseek-GPU and change its results little.** Foldseek-GPU stores 9.05 bytes per residue, 6.13 of them for C-alpha coordinates (Table 2). It uses these to rescore its alignments. We removed them and repeated the search. With default settings, precision does not change (0.868 at depth 100 and 0.561 at depth 1,000 in both cases).
With 10,000 candidates, precision at depth 1,000 falls by 0.008 [0.005, 0.013], from 0.734 to 0.725, and the share of the 100 nearest neighbours that is found from 0.805 to 0.795 (Table 1). The database is then 2.93 bytes per residue, and a query takes 0.12 s instead of 0.21 s.
For a list of hits, coordinates are thus the most expensive and least useful part of the database. Without them, however, a hit cannot be superposed, and its TM-score cannot be computed.

**A coarse trace costs 0.73 bytes per residue.** We store C-alpha coordinates with a predictive codec that has a step size of 0.45 Å (0.23 Å root-mean-square
error, 0.94 Å at most in the 7.5 million entries; Supplementary Table 4). Amino acids are coded with the geometry as context (0.50 bytes), 3Di strings are compressed
(0.30), and names and offsets add 0.03 (Table 2). The total of 1.56 bytes per residue is 1.9 times less than Foldseek-GPU without coordinates, 5.8 times less than Foldseek-GPU as distributed and 11.5 times less than zerop v2, of whose 17.9 bytes 10.5 are the index.
The lead over the coordinate-free form comes from compression and not from leaving something out: that form stores letters as single bytes and spends 0.74 bytes on names and offsets. If it were compressed in the same way it would need about 0.85 bytes per residue (Methods). Such a version does not exist, but it shows that the coarse trace, and not the sequence data, is the largest part of a compact database.

An alignment stage does not notice the loss of detail. When candidates are aligned with the features of zerop, computed from the trace, precision and the share of neighbours found agree to within
0.001 whether it reads the lossy or the exact coordinates (Extended Data Table 4).

**One vector per structure loses most neighbours.** A vector is the smallest index for the first stage: 32 bytes per entry instead of 264. On domain databases it is enough. On SCOPe40 test folds the search with a vector as first stage reaches ROC5 values of 0.913, 0.670 and 0.211 for family, superfamily
and fold, close to zerop v2 (0.910, 0.662, 0.200) and higher than Foldseek-GPU (0.879, 0.573, 0.125; Extended Data Table 2). On CATH, used for no choice, it is level with zerop v2 and better than Foldseek-GPU (Extended Data Table 3). Our reruns of zerop and
Foldseek are compared with published values in Extended Data Table 1.

At 7.5 million entries this changes. Precision among the first 100 hits is still similar to that of the other tools, but the search returns only 28-34 % of the 100 nearest
neighbours of a query, against 67-81 % for Foldseek-GPU and 70-81 % for zerop v2 (Table 1). Fig. 1 shows the cause. The shortlist of 3,000 or 10,000 candidates contains 28 % or 34 % of the neighbours, and the
final lists contain the same share. The neighbours are missing before the alignment starts. Compression of the vector is not the main reason: the
uncompressed vector reaches 39 % at 10,000 candidates, and 48 % with a supervised metric (42 % in the 32-byte form that is timed in Table 1). Cascades of shorter codes and query expansion do not help either (Supplementary Note 4,
Supplementary Table 6). The vector is not the smaller solution on disk either, because its rerank needs a further 256 bytes per entry (2.66 bytes per residue in total).

**One letter per residue recovers them.** The first stage of Foldseek-GPU slides the 3Di string of the query along the string of every entry without gaps. Its best
1,000 entries contain 67 % of the neighbours, more than the best 50,000 of any vector we tested, and its best 10,000 contain 82 % (Fig. 1). Adding
the shortlist of the vector raises this only to 83 %, although the longer list of 20,000 candidates does improve precision at depth 1,000 from 0.75 to 0.80 (Extended Data Table 5). The vector also works poorly as a filter in front of the scan: keeping 1 % of the database keeps 46-61 % of the
neighbours (Extended Data Table 5).

**Coarse coordinates are enough to rank the hits.** This leads to a simple search. The 3Di string selects 10,000 candidates, and Foldseek's program aligns them as strings, without coordinates. We then decode the coarse trace of each candidate, superpose it on the query with the aligned residues, and compute the TM-score. The best 3,000 are realigned by dynamic programming on the superposed traces.
The hits are ranked by TM-score, normalised by the query. No parameter is fitted, and nothing is stored beyond the 1.56 bytes per residue.

With the same candidates, this ranking has a precision of 0.780 at depth 1,000, against 0.725 for Foldseek-GPU without coordinates (difference 0.055 [0.043, 0.067]) and 0.734 with them (0.046 [0.037, 0.057]; Table 1, Extended Data Table 8). The effect on the best hits is larger: the first 100 hits contain 73 % of the 100 nearest neighbours, against 54 % for Foldseek-GPU with coordinates and 50 % for zerop v2.
The first 1,000 contain 81 %, close to the 82 % that the first stage passes on. zerop v2 reaches a precision of 0.703 with its default of 1,000 candidates and 0.794 with 10,000. The difference between our search and the latter is not significant (-0.014 [-0.035, 0.005] at depth 1,000), and both find 81 % of the neighbours among the first 1,000 hits; among the first 100, ours finds more (73 % against 53 %). zerop v2 pays for its precision with 17.9 bytes per residue and 0.84 s per query.

The coarse trace costs nothing in accuracy: the same search on the original coordinates gives the same precision to within 0.001 (Extended Data Table 8). Superposition of the given string alignment alone, without realignment, already reaches 0.755. Realigning all 10,000 hits instead of 3,000 adds 0.005 (Extended Data Table 5). TM-align on the original coordinates, a slower and more thorough search for the best superposition, reaches 0.814.

The settings were chosen on the queries of Table 1. We then ran the search once on 300 held-out queries (Table 3). Precision at depth 1,000 is 0.796, higher than that of Foldseek-GPU without coordinates by 0.046 [0.038, 0.056], with coordinates by 0.039 [0.031, 0.047], and of zerop v2 with 1,000 candidates by 0.078 [0.054, 0.103]. zerop v2 with 10,000 candidates reaches 0.804, which is not significantly different from ours (-0.008 [-0.032, 0.014]). The vector as first stage is no longer ahead of default Foldseek-GPU on these queries.

**Two rankings for two questions.** Our score and the reference are both TM-scores normalised by the query, so part of this gain is agreement in definition. Two other measures show the other side. Among the first 1,000 hits, the share of members of the query's SCOPe superfamily, which is defined without TM-scores, is slightly lower than for Foldseek-GPU without coordinates (0.165 against 0.182; difference -0.017 [-0.032, -0.006]).
On held-out queries the difference is not significant (-0.010 [-0.022, 0.001]). And the hits are longer chains, 2.2 times the length of the query in the median, so precision is lower when the TM-score is normalised by the hit (0.25 against 0.28; Extended Data Table 6). This ranking thus finds structures that contain the shape of the query, and is not better at finding its relatives. zerop v2, which starts from a vector, finds far more superfamily members: 36 % with 10,000 candidates and 59 % with 1,000 (Extended Data Table 6).

Domain benchmarks show the same. With the settings used at 7.5 million entries, ROC5 on SCOPe40 test folds is 0.869, 0.597 and 0.126 for family, superfamily and fold, no better than Foldseek-GPU at its default (0.879, 0.573, 0.125) and below zerop v2 (0.910, 0.662, 0.200; Extended Data Table 2). On CATH it is better than default Foldseek-GPU and below zerop v2 for homologous superfamilies (0.661 against 0.627 and 0.707; Extended Data Table 3).

Relatives share sequence and local structure as well as shape, and usually length. For this question we use a second ranking of the same candidates, without extra cost: the score of the string alignment, multiplied by the TM-score and by the square root of the length ratio of query and hit. It has no fitted weight. We chose it among six such products on the SCOPe development folds, after seeing the results above.
On the test folds it reaches 0.911, 0.640 and 0.186, higher than Foldseek-GPU at all levels even when that aligns all targets (0.897, 0.602, 0.136), equal to zerop v2 for families, below it for superfamilies (-0.023 [-0.037, -0.010]), and not significantly different for folds. On CATH, used for no choice, it is slightly better than zerop v2 for homologous superfamilies (0.718 against 0.707; +0.011 [0.003, 0.020]) and level for topologies (Extended Data Tables 2 and 3, Extended Data Table 9). These values of zerop v2 are for its default of 1,000 candidates. With 10,000, as many as our search uses, it is better than our second ranking for superfamilies (0.686 against 0.640 on SCOPe40, 0.733 against 0.718 on CATH) and for folds or topologies (0.215 against 0.186, 0.151 against 0.129).
At 7.5 million entries it finds 22 % of the superfamily members, against 18 % for Foldseek-GPU, and 21 % against 16 % on held-out queries, at the same precision as Foldseek-GPU (0.732 against 0.734; Table 1). zerop v2 with 10,000 candidates finds more (36 % of the members on both query sets) and is more precise (0.794). It finds fewer of the nearest neighbours by TM-score (0.77 against 0.81). A user has to choose between similar shape and common family, but both rankings come from the same database and the same run.

**The two first stages find different things.** The queries are SCOPe domains, and the database also contains the other SCOPe domains. With the vector as first stage, 44 % of the members of the same superfamily are among the first 1,000 hits, against 14-23 % for all searches that start from the 3Di scan (Extended Data Table 6). The vector prefers entries of
similar length (its hits have a median length of 1.1 times the query), while the scan also finds the domain inside longer chains. When the TM-score is normalised by the length of the hit, which penalises longer chains, the
vector is the more precise first stage (0.55 at depth 1,000). Which first stage is better thus depends on the question.

**Time.** On one A40 GPU and 16 CPU threads, in a batch of 300 queries, the whole search run as one command takes 0.23 s per query (Table 4). Run alone, the scan with the string alignment takes 0.12 s, and decoding, superposition, realignment and output about 0.10 s on the CPU. Without realignment a query takes 0.19 s. The traces can also be decoded on the GPU, with byte-identical result lists: in a later comparison on one day, at a load of 30 to 45, the whole search took 0.18 s instead of 0.20 s (0.16 against 0.18 s without realignment). Foldseek-GPU takes 0.12 s without coordinates and 0.21 s with them for the same number of candidates (0.13 and 0.24 s on the day of our run), and 0.08 s with its default settings. zerop v2 takes 0.57 s with 1,000 candidates and 0.84 s with 10,000. The time of our search does not include unpacking the strings at the start of a session (Methods).

An earlier version of our search aligned the candidates with the residue features of zerop, recomputed from the decoded trace. It was slower, at 1.8 s per query, and less precise (0.745 at depth 1,000), so we do not use it (Table 4, Extended Data Tables 5 and 7). Features that must be recomputed did not pay off here, whereas strings and a superposition did.

The second stage depends on the number of candidates and not on the size of the database, whereas the scan grows linearly: Foldseek-GPU needs 8-11 ms more per
additional million entries (Extended Data Table 7). The scan alone, measured up to 150 million entries on one GPU (a database repeated 20 times),
takes 1.3 s per query there (Extended Data Table 7). At a billion entries this extrapolates to about 8.5 s, if its 264 GB index fitted on the GPU, for our search as for Foldseek-GPU. The 0.1 s for ranking would then be about 1 % of the total. The scan of 32-byte codes was measured up to a billion synthetic entries at 27 ms.

**At 43 million entries.** We repeated the search on the 43,465,746 AFDB50 entries whose coordinates we had, with the SCOPe40 domains added. These are the first 65 % of the archive, not a random sample. The database takes 1.57 bytes per residue, and unpacking its strings at the start of a session took 87 s with 40 threads. Precision at depth 1,000 was 0.895 against 0.874 for Foldseek-GPU with coordinates and the same number of candidates (difference 0.020 [0.014, 0.028]), and 0.914 against 0.894 on the held-out queries (0.020 [0.013, 0.028]; Extended Data Table 10). The family ranking had the precision of Foldseek-GPU and found more members of the query's SCOPe superfamily in the first 1,000 hits (0.086 against 0.059; held-out 0.061 against 0.030), whereas the main ranking found fewer (0.037 and 0.023). zerop v2 was not run at this size. On a heavily loaded machine (load 104 to 162) the scan with the string alignment took 0.49 s per query and the whole search 0.57 s with decoding on the GPU and 0.62 s on the CPU; no time of Foldseek-GPU with coordinates was taken, so these times are not a comparison.

**A smaller scan.** A patch to the scan library that packs the 3Di letters into 5 bits returned the same candidate lists and used 7,851 instead of 12,073 MiB of GPU memory at 43 million entries, for 3 % more time (median of nine runs each, on a loaded machine). It is not yet part of the search command. At a billion entries the strings would take 165 instead of 264 GB.""")

DISCUSSION = md("""## Discussion

What must a database of a billion structures store? To find and align candidates, the sequence and the 3Di string are sufficient. Foldseek-GPU gives almost the same list without the coordinates that fill two thirds of its disk space. To rank the candidates by structural similarity, coordinates are needed, but a trace of 0.73 bytes per residue serves as well as one of 6 bytes.
Together this puts a billion structures on 0.41 TB of disk, less than the coordinate-free form of Foldseek-GPU needs, and the search on it is more precise than that of Foldseek-GPU with full coordinates, at a similar time.

The result is simple. Every part exists: the scan and the string alignment are those of Foldseek, the superposition and the dynamic programming follow TM-align, and the ranking has no fitted parameter. New are the coarse codec and the observation that the coordinates can be this coarse, and can be used this late, without loss.

The first stage cannot be reduced as far. A single vector per structure is attractive because its scan is almost free, and on small domain databases it matches methods that
compare residues. Among millions of full-length models it misses most of the nearest neighbours by TM-score. Benchmarks on SCOPe or CATH do not show this. A likely
reason is that a vector describes a whole chain, while many neighbours share only a part with the query. We tested this with more than one vector per chain (set A, share of the 100 nearest neighbours among the first 10,000 candidates). One vector per chain found 0.39 of them, adding a vector for each structural domain 0.66, adding vectors for pieces of equal length 0.54, and the 3Di scan 0.82. Much of the loss therefore comes from averaging over domains, but not all of it. The reference pool came from searches with strings and chain vectors, which can only lower the share found by domain vectors. For relatives of a domain rather than similar shapes, the vector was the better first stage.

Limits:

- *Memory is not reduced.* The strings are unpacked into memory when a search session starts, one byte per residue each for 3Di (on the GPU) and amino acids (in host memory). At a billion entries this is 264 GB of each. Unpacking took 27 s with 16 threads for 7.5 million entries, which extrapolates to one hour for a billion.
- *Time was measured on a shared machine.* No other program used the GPU, but the CPUs carried other work.
- *Score and reference are both TM-scores.* The gain of the main ranking is in finding similar shapes. For relatives the second ranking is needed, and on SCOPe40 superfamilies zerop v2 remains better.
- *No search at a billion entries was run.* Sizes are measured at 7.5 million entries and scale linearly. Times at a billion are extrapolated, except for the scan
  of synthetic codes. Accuracy at a billion entries is unknown. The scan needs 264 GB of GPU memory there, about six 48-GB GPUs, unless the string is streamed or split (about 165 GB with the 5-bit patch). The largest database searched has 43 million entries.
- *The size of Foldseek-GPU is not optimised.* Compressed strings and names would shrink it further, with or without coordinates.
- *zerop v2 with 10,000 candidates is as precise as our search* at depth 1,000 and finds more superfamily members. The advantage of our search over it is size and time, and the share of the nearest neighbours among the first 100 hits. On SCOPe40 and CATH zerop v2 with 10,000 candidates is more accurate than both of our rankings for superfamilies.
- *The second ranking was designed after the first had been tested on SCOPe40 and CATH.* Its form was chosen on development folds only, but the wish for it came from the test results.
- *Host memory.* The rerank of the vector shortlist keeps 256 bytes per entry in host memory (256 GB at a billion entries). The search with the 3Di scan does not need it.
- *Fitted parts.* The codec is fitted on AlphaFold entries outside the benchmark, and the 3Di alphabet comes from Foldseek (Supplementary Note 2). Vectors and codes, which the final search does not use, are fitted on SCOPe development folds and 100,000 random entries of the database.
- *The reference pool* for the 100 nearest neighbours consists of the best entries of two exhaustive searches (zerop and Foldseek), so a neighbour that both miss is not counted.
  Exhaustive Foldseek contributes to the pool, which favours the 3Di string. Other definitions of a true neighbour are in Extended Data Table 6.""")

METHODS = md("""## Methods

**Database.** 7,503,768 entries (1.97 billion residues) sampled from the AFDB50 clusters[@clusters] of the AlphaFold database. The SCOPe40 domains are added to it as known relatives. Sizes are file sizes of all files a search opens, except that the codes and vectors of the embedding are counted by their length. For Foldseek-GPU we count the padded 3Di copy that its server loads into GPU memory, and not the original 3Di string, which the GPU search does not open. Foldseek-GPU without C-alpha is the same database without its coordinate files. Its size after compression is an estimate: 0.52 bytes per residue for amino acids (4.17 bits, their entropy without context), and our values for 3Di strings, names and offsets. The index of zerop v2 is
streamed to the GPU and need not be resident. Terabytes at a billion entries are bytes per residue times 262 billion residues.

**Compressed strings and start of a search.** The 3Di strings are compressed with zstd in blocks of 16.8 million residues; amino acids are part of the coordinate code. At the start of a session a loader unpacks both into memory in the form that Foldseek's GPU search opens. It orders the entries by length, as Foldseek does, so no further index is stored. Its output was compared with Foldseek's own database entry by entry: all 3Di strings are identical, and 8,161 of 1.97 billion amino acid letters differ (unknown or masked residues). With the loaded database and the candidates of the scan, alignment and ranking gave the same result as with Foldseek's files in 299,990 of 300,000 lines; the others differ in the third decimal of the score or by one hit.

**Coordinate codec.** Each C-alpha atom is predicted in the local frame of the three previously decoded atoms. Its direction is rounded to a cell of a near-equal-area grid on a sphere of radius 3.8 Å, and its
distance to a separate step; both have a step size of 0.45 Å. Because prediction uses decoded atoms, errors do not accumulate. The encoder keeps eight partial solutions and minimises squared error plus bit cost.
Cells are entropy-coded with the two previous cells as context, and amino acids with the decoded virtual dihedral angles as context. Decoding uses integers only and gives identical results on CPU and GPU. Coordinates
are stored up to rotation and translation.

**Embedding.** The vector of a structure joins the 512 dimensions of the zerop v1 vector[@zerop2] and 256 dimensions of a count vector of 3Di 3-mers (smoothed with the 3Di substitution
matrix, square root, projection fitted on development folds; weight 0.5). Half of the mean similarity of an entry to its nearest neighbours in the database is subtracted from its scores, a correction for entries that are close to everything[@csls].
Vectors are compressed to 256 bits by iterative quantization[@itq] and scanned; the best 30,000 entries are reranked with 256-byte vectors. "Supervised" adds within-class covariance normalisation[@wccn]
fitted on the superfamilies of the development folds.

**Search.** Candidates are the best 10,000 entries of the ungapped GPU prefilter of Foldseek[@foldseek,mmgpu] with default scoring. They are aligned by Foldseek's local alignment of 3Di and amino acid letters. For each hit the C-alpha trace is decoded, and the aligned residue pairs are superposed so that the TM-score[@tmscore] with the length of the query is maximal. We use that the maximum of the sum of 1/(1+d²/d0²) is a fixed point of a least-squares superposition with weights 1/(1+d²/d0²)², and iterate
from the superposition of all pairs, for up to 12 rounds. The 3,000 hits with the highest score are realigned: a global alignment on 1/(1+d²/d0²) between all residues, with a gap opening penalty of 0.6 and no extension penalty as in TM-align[@tmalign], followed by the same superposition, for up to two rounds. Hits are sorted by the resulting TM-score. The numbers 3,000 and two and the single start were chosen on the queries of Table 1. The family ranking sorts the same hits by b · t · (Lq/Lt)^½, with b the bit score of the string alignment, t the TM-score and Lq and Lt the lengths of query and hit. On the SCOPe development folds it had the highest mean ROC5 of the three levels among t, bt, t(Lq/Lt)^½, b·t·(Lq/Lt)^½, and the two products with Lq/max(Lq, Lt).
The program is written in C++ for CPUs, with an optional decoder for the GPU. The query uses its original coordinates.

**Alignment with features** (rows with an embedding or with feature alignment). Candidates are decoded and their features computed. They are aligned to the query by local alignment[@sw] with affine gaps[@gotoh] on the scores of zerop (feature cosine and 1.4 times BLOSUM62[@blosum]; gap open 21, extend 2.1). The score, divided by the square root of
the shorter length, selects the candidates that are superposed and rescored by TM-score[@tmscore]: 1,000 of 3,000, or 3,000 of 10,000.

**Settings of the other tools.** Foldseek-GPU: default (1,000 candidates); `-e inf`, which reports hits without a limit on the E-value; and `--max-seqs 10000 -e inf`, which also aligns 10,000 candidates. Without C-alpha files the same program and settings are used; it reports that coordinates are missing and ranks by its string alignment score. zerop v2: diagonal GPU prefilter, 1,000 candidates (default) or 10,000, rescoring in 3D.

**Benchmarks.** SCOPe40 2.01[@scope]: 11,202 domains with complete backbones. Folds were split at random into development (392 folds, 3,388 domains) and test (802 folds, 7,814 domains). Everything that is fitted on SCOPe uses development
folds only. CATH 4.2 S40[@cath]: 1,000 random queries against 30,744 domains. On both sets our search used 10,000 candidates, the codec fitted on AlphaFold entries, and the CPU version of the ungapped scan. On SCOPe40 this is nearly every target, so Foldseek-GPU with all targets is the matching comparison; zerop v2 (commit b369db8) used 1,000 candidates, its default, and 10,000. Pairwise alignment: HOMSTRAD[@homstrad], MALIDUP[@malidup] and MALISAM[@malisam] (Supplementary Table 2).

**Accuracy on domains.** ROC5 is the share of true positives ranked before the fifth false positive, averaged over queries. Positives are members of the same family; of the same
superfamily but another family; and of the same fold but another superfamily. False positives have another fold (SCOPe) or topology (CATH).

**Accuracy at 7.5 million entries.** The queries are 300 SCOPe40 domains from test folds. Precision at depth k is the share of the first k results with a TM-score of at least 0.5, normalised by the
query length and computed by TM-align; missing results count as wrong. The 100 nearest neighbours of a query are the entries with the highest TM-scores in a pool made of the best 5,000 entries of an exhaustive zerop search and
the best 1,000 of an exhaustive Foldseek search. A second, disjoint set of 300 queries was used only for the final comparison (Table 3).

**Statistics.** Intervals are 95 % intervals from 10,000 bootstrap samples of whole folds or topologies of the queries. Differences are paired by query. No correction for multiple
comparisons was made.

**Time.** Wall time for a batch of 300 queries on one NVIDIA A40 with an AMD EPYC 7643 host, divided by 300. The time of our search is that of one command that runs Foldseek's search without C-alpha and then our ranking program, which includes opening the database and writing the result, with 16 threads each (median of three repeats). The GPU server holds the unpacked strings; unpacking them at the start of a session is not included. Times of the rows with an embedding or feature alignment are sums of separately measured stages, with up to 50 CPU threads. Decoding is the best of three runs; features and alignment were run once. Times of Foldseek-GPU are wall times of the whole
command with a running GPU server and 16 threads, median of three repeats without another process on the GPU. With coordinates they come from an earlier day; repeats on the day of the coordinate-free runs, when the CPUs were busier, gave 100 ms (default) and 230 ms (10,000 candidates). We report the lower values. The time of zerop v2 is the wall time of its search command. For the 3Di scan with feature alignment, every stage was measured on its own candidates. Programs and hardware are described in Supplementary Note 1 and Supplementary Table 1.""")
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
FIG2 = code(r'''show('### Fig. 2. Size, accuracy and time')
d = pd.read_csv('data/nm_main.csv'); d.columns = ['m', 'b', 'tb', 'gpu', 'ms', 'p100', 'p1000', 'r']; d['est'] = d.ms.astype(str).str.startswith('~'); d['ms'] = d.ms.astype(str).str.lstrip('~').astype(float)
d = d[~d.m.str.endswith('GPU, -e inf') & ~d.m.isin(['embedding first stage, 3,000 candidates', 'this work, superposition only', 'this work, family ranking', '3Di scan with feature alignment, 10,000 candidates', '3Di scan with feature alignment, 3,000 candidates'])].reset_index(drop=True); fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.6))
COL = lambda m: '#1f5fa8' if m.startswith('this') else ('#2f8f6b' if 'without' in m else ('#c07a1e' if m.startswith('Fold') else ('#8a5aa8' if m.startswith('zerop') else '#7a7a7a')))
LAB = lambda m: m.replace(' as first stage', '').replace(' first stage', '').replace('--max-seqs 10000 -e inf', '10,000 candidates').replace(', GPU + 3D', '')
for ax, c, t in ((axs[0], 'p1000', 'precision at depth 1,000'), (axs[1], 'r', 'share of 100 nearest neighbours found'), (axs[2], 'ms', 'ms per query (7.5 million entries)')):
    for i, x in enumerate(d.itertuples()):
        y = getattr(x, c); ax.plot(x.b, y, 'o', color=COL(x.m), ms=5, mfc='white' if c == 'ms' and x.est else COL(x.m)); near = [k for k, z in enumerate(d.itertuples()) if k != i and abs(np.log(z.b / x.b)) < .15 and abs((np.log(getattr(z, c) / y) / 4) if c == 'ms' else getattr(z, c) - y) < .06]
        left = any(d.b[k] > x.b for k in near); ax.annotate(str(i + 1), (x.b, y), xytext=(-5 if left else 5, 0), textcoords='offset points', fontsize=7, va='center', ha='right' if left else 'left', color=COL(x.m))
    ax.set_xscale('log'); ax.set_xlim(1.1, 27); ax.set_xticks([1.5, 3, 9, 18]); ax.set_xticklabels(['1.5', '3', '9', '18']); ax.minorticks_off(); ax.set_xlabel('disk, bytes per residue'); ax.set_ylabel(t)
    if c == 'ms': ax.set_yscale('log'); ax.set_ylim(40, 5000)
    else: ax.set_ylim(0, 1)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(rect=(0, .23, 1, 1))
for i, m in enumerate(d.m): fig.text(.06 + .5 * (i // 4 if len(d) <= 8 else i // 5), .19 - .04 * (i % (4 if len(d) <= 8 else 5)), f'{i + 1}  {LAB(m)}', fontsize=6.5, color=COL(m), va='center')
fig.savefig('figures/nm_fig2_size_accuracy.pdf'); fig.savefig('figures/nm_fig2_size_accuracy.png', dpi=150); display(fig); plt.close(fig)
show('**Fig. 2.** Each point is one configuration of Table 1 (some variants are left out). Blue: this work. Grey: embedding as first stage. Green: Foldseek-GPU without C-alpha. Orange: Foldseek-GPU as distributed. Purple: zerop v2.')''')
T_MAIN = [tab("nm_main.csv", "### Table 1. Size, time and accuracy at 7.5 million AlphaFold entries\n\nEach row is one configuration for which size, time and accuracy were measured. Index: bytes per entry that the first stage scans; "
              "zerop v2 streams its index, the others keep it on the GPU. Time: batch of 300 queries on one A40. Precision (P): TM-score of at least 0.5, normalised by the query. Recall: share of the 100 nearest neighbours in the first 1,000 hits. "
              "Size at a billion entries is linear in the number of entries. Differences with intervals: Extended Data Table 8.")]
T_BYTES = tab("nm_bytes.csv", "### Table 2. Bytes per residue by component\n\nFile sizes at 7.5 million entries. The embedding column has the same data and a vector per structure as first stage. zerop v2 stores no 3Di string. The 3Di string of Foldseek-GPU is its first-stage index. Foldseek-GPU without C-alpha cannot return or superpose structures.")
T_HOLD = tab("nm_holdB.csv", "### Table 3. Held-out queries at 7.5 million entries\n\n300 further queries from test folds. No setting was chosen on them, and the search of this work was run on them once. The row with the vector as first stage was run with exact coordinates.")
T_TIME = tab("nm_time_stages.csv", "### Table 4. Where the time goes: ms per query by stage\n\nBatch of 300 queries, 7.5 million entries, one A40. Stages were timed separately, except the total of the first row, which is one command: its stage values are from separate runs and do not add up to it exactly (~). For comparison, a whole query takes 123 ms with Foldseek-GPU without C-alpha (10,000 candidates).")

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
HELD = code(r"""show('### Extended Data Table 7. Time\n\n(a) Feature computation for the candidates of a query, by batch size. Queries of a batch share candidates.')
nm('nm_features.csv', ''); nm('nm_fs_ladder.csv', '(b) Foldseek-GPU at different database sizes, whole command, median of three repeats.')
try: d = pd.DataFrame(json.load(open('/home/noahh/frontier_testbed/zerop_master/e_review/nm/e6/s3_scan32.json'))).T[['N', 'B', 'mode', 'ms_per_query']]; d.columns = ['entries', 'queries per batch', 'where', 'ms/query']; d['where'] = d['where'].map({'device': 'GPU memory', 'host_stream_pinned': 'streamed from host'}); d['entries'] = [f'{int(x):,}' for x in d['entries']]; d['ms/query'] = [round(float(x), 1) for x in d['ms/query']]; d.reset_index(drop=True).to_csv('data/nm_scan32.csv', index=False)
except FileNotFoundError: pass
nm('nm_scan32.csv', '(c) Scan of synthetic 32-byte codes on one A40.'); nm('nm_scan_ladder.csv', '(d) Ungapped 3Di scan on one A40 by database size: the 7.5 million entries repeated 1 to 20 times, 300 queries, median of three repeats.')""")


def number(cells, title="## References"):
    x = refs.number([(c.cell_type, c.source) for c in cells], title)
    return [(md if k in ("markdown", "md") else code)(s) for k, s in x]


def structure():
    main = [md("# What a database of a billion protein structures needs to store\n\n*Main text with 6 display items; Extended Data: `extended_data.html`; Supplementary Information: `supplement.html`.*"),
            SETUP, NM_LOAD, ABSTRACT, INTRO, RESULTS] + T_MAIN + [FIG1, T_BYTES, FIG2, T_HOLD, T_TIME, DISCUSSION, METHODS, AVAIL]
    ed = [md("# Extended Data\n\n*Cited from the main text.*"), SETUP, NM_LOAD, PUBL,
          tab("nm_scope.csv", "### Extended Data Table 2. Accuracy on SCOPe40 test folds\n\nROC5 with 95 % intervals, 7,814 queries. The rows with a vector as first stage use 1,000 candidates. The interval of the row with lossy coordinates was not computed. Paired differences: Extended Data Table 9."),
          tab("nm_cath.csv", "### Extended Data Table 3. Accuracy on CATH S40\n\nROC5 with 95 % intervals, 1,000 queries. All settings were chosen on SCOPe or at 7.5 million entries. Paired differences: Extended Data Table 9."),
          tab("nm_lossy.csv", "### Extended Data Table 4. Lossy against exact coordinates at 7.5 million entries\n\nSame shortlist of 3,000 candidates (32-byte codes, rerank with uncompressed vectors), all rescored in 3D; only the coordinates differ. 300 queries."),
          tab("nm_lists.csv", "### Extended Data Table 5. Precision and neighbours found at 7.5 million entries, all configurations\n\n(a) Result lists. TM-score normalised by the query unless marked."),
          tab("nm_ceiling.csv", "(b) All values of Fig. 1: share of the 100 nearest neighbours among the entries kept by the first stage."), TRUTHS, HELD,
          tab("nm_diff.csv", "### Extended Data Table 8. This work minus other searches\n\n7.5 million entries, 300 queries of Table 1 and 300 held-out queries, mean paired difference with 95 % interval over folds."),
          tab("nm_domain_diff.csv", "### Extended Data Table 9. This work minus other searches on domain benchmarks\n\nPaired difference of ROC5 with 95 % interval over folds (SCOPe40) or topologies (CATH). 10,000 candidates."),
          tab("nm_af50.csv", "### Extended Data Table 10. Search at 43 million AlphaFold entries\n\n43,465,746 AFDB50 entries (the first 65 % of the archive) and the SCOPe40 domains. Set A: the 300 queries of Table 1; set B: the 300 held-out queries. Precision (P): TM-score of at least 0.5, normalised by the query. Superfamily: share of the other-family members of the query's SCOPe superfamily found. All searches align 10,000 candidates.")]
    si = supplement(md, code, SETUP, NM_LOAD, tab)
    txt = "\n".join(c.source for c in main); s_ = "\n".join(c.source for c in si); e_ = "\n".join(c.source for c in ed)
    for kind, body in (("Extended Data Table", e_), ("Supplementary Table", s_), ("Supplementary Note", s_)):   # every item cited, every citation resolved
        have = set(re.findall(r"#+ " + kind + r" (\d+)\.", body)); cited = set(re.findall(kind + r" (\d+)", txt if kind.startswith("Ext") else txt + e_ + re.sub(r"#+ .*", "", s_)))
        assert have == cited, (kind, "have", sorted(have, key=int), "cited", sorted(cited, key=int))
    return number(main), ed, number(si, "## Supplementary references")
