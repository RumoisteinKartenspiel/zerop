# Status of this fork (2027-01-01)

Work branch `frontier-engine` (same commit as `main`). Paper: `paper/pdf/` (Nature layout), text in `paper/structure.py`, figures in `paper/typeset.py`; search code: `rescore3d/`.

## What exists
- Search without feature computation: Foldseek string search, then TM-score ranking on a coarse C-alpha trace.
- Compact database: 1.56 B/residue on disk, loader in `rescore3d/zload.cpp`.
- At 7.5 M entries: about 0.23 s per query, precision at depth 1,000 of 0.780 (set A) and 0.796 (held-out set B).

## Where it stands against zerop v2
With 10,000 candidates zerop v2 is as precise as this search at depth 1,000 (0.794 and 0.804 against 0.780 and 0.796; no
significant difference) and finds more SCOPe superfamily members. This search is smaller (1.56 against 17.9 B/residue),
faster (0.23 against 0.84 s per query) and finds more of the 100 nearest neighbours among its first 100 hits (73 against 53 %; second query set, pooled reference: 79 against 54 %).
This gain is for neighbours defined by TM-score, by which the search also ranks; see the LDDT reference in Extended Data Table 6c.

On domain benchmarks zerop v2 with 10,000 candidates is more accurate than both of our rankings at superfamily level: SCOPe40
test folds 0.686 against 0.640 (family ranking) and 0.597 (TM-score), CATH S40 0.733 against 0.718 and 0.661 (ROC5).

## What is missing
1. **Memory** is not reduced: strings are unpacked to one byte per residue.
2. **No search at 1 billion entries**; scan time is measured up to 150 million, accuracy up to 43.5 million.
3. Data and code availability, authors and title.

## Finished 2027-01-01 (in the paper)
0. Size of the trace (E40): precision at depth 1,000 is the same from 0.39 to 12 bytes per residue; neighbours in the first 100 fall from 74.0 to 73.7 % at 0.73 bytes, 72.9 % at 0.52 and 70.2 % at 0.39.
   Without amino acids in the alignment (E41) the TM-score ranking does not change. Neighbours by LDDT (E42) and for the second query set (E43).
1. Decode on the GPU: identical lists; 0.18 against 0.20 s per query at 7.5 million entries.
2. 3Di scan with 5 bits per residue: identical lists, 7.9 instead of 12.1 GiB at 43.5 million entries. Still a patch to the scan library.
3. Search on 43.5 million AFDB50 entries (65 % of the archive, its first part): precision at depth 1,000 of 0.895 (A) and 0.914 (B), against 0.874 and 0.894 for Foldseek-GPU with C-alpha. zerop v2 not run at this size.
4. Domain-level vectors: 39 % of the 100 nearest neighbours with one vector per chain, 66 % with domain vectors, 82 % with the string scan.

## Upstream
This fork starts from `ronboger/zerop` at commit 537e1ed (MIT). Upstream changed its license on 2026-12-25; nothing from
after that change is included here.
The comparisons with zerop v2 run its commit b369db8 (2026-12-17, MIT), from before that change; its code is not part of this fork.
