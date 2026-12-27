# Status of this fork (2026-12-27)

Work branch `frontier-engine` (same commit as `main`). Paper draft: `paper/html/paper.html`; search code: `rescore3d/`.

## What exists
- Search without feature computation: Foldseek string search, then TM-score ranking on a coarse C-alpha trace.
- Compact database: 1.56 B/residue on disk, loader in `rescore3d/zload.cpp`.
- At 7.5 M entries: about 0.23 s per query, precision at depth 1,000 of 0.780 (set A) and 0.796 (held-out set B).

## What is missing
1. **zerop v2 comparison.** The text compares with zerop v2 at its default of 1,000 candidates. The finished run with 10,000
   candidates is in the tables: precision at depth 1,000 of 0.794 (A) and 0.804 (B), at or above this work, at 843 ms and
   17.9 B/residue. The abstract and results must say so; the advantage here is size and time, not precision.
2. **Stale sentences.** `paper/structure.py` still calls finished runs "queued" (zerop v2 at 10,000; whole search as one
   command), and the Limits still say that time is a sum of two parts and that v2 had 1,000 candidates only.
3. **Scan times.** The run up to 150 M entries finished; the text still extrapolates from 7.5 M.
4. **Memory** is not reduced: strings are unpacked to one byte per residue.
5. **No search at 1 billion entries**; accuracy there is unknown.
6. Data and code availability, authors and title.

## Planned (not started)
1. Fix points 1-3 and rebuild the paper.
2. Decode on the GPU (about half of the CPU time of the second stage).
3. 3Di scan with 5 bits per residue in GPU memory (165 GB instead of 264 GB at 1 billion entries).
4. End-to-end run on the full AFDB50 (about 55 M entries); needs about 100 GB more structures.
5. Domain-level vectors, to test why a single vector misses neighbours.

## Upstream
This fork starts from `ronboger/zerop` at commit 537e1ed (MIT). Upstream changed its license on 2026-12-25; nothing from
after that change is included here.
