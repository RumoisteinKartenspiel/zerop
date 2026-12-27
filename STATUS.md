# Status of this fork (2026-12-27)

Work branch `frontier-engine` (same commit as `main`). Paper draft: `paper/html/paper.html`; search code: `rescore3d/`.

## What exists
- Search without feature computation: Foldseek string search, then TM-score ranking on a coarse C-alpha trace.
- Compact database: 1.56 B/residue on disk, loader in `rescore3d/zload.cpp`.
- At 7.5 M entries: about 0.23 s per query, precision at depth 1,000 of 0.780 (set A) and 0.796 (held-out set B).

## Where it stands against zerop v2
With 10,000 candidates zerop v2 is as precise as this search at depth 1,000 (0.794 and 0.804 against 0.780 and 0.796; no
significant difference) and finds more SCOPe superfamily members. This search is smaller (1.56 against 17.9 B/residue),
faster (0.23 against 0.84 s per query) and finds more of the 100 nearest neighbours among its first 100 hits.

## What is missing
1. **zerop v2 with 10,000 candidates on SCOPe40 and CATH** was not run (1,000 there).
2. **Memory** is not reduced: strings are unpacked to one byte per residue.
3. **No search at 1 billion entries**; scan time is measured up to 150 million, accuracy there is unknown.
4. Data and code availability, authors and title.

## Planned (not started)
1. Decode on the GPU (about half of the CPU time of the second stage).
2. 3Di scan with 5 bits per residue in GPU memory (165 GB instead of 264 GB at 1 billion entries).
3. End-to-end run on the full AFDB50 (about 55 M entries); needs about 100 GB more structures.
4. Domain-level vectors, to test why a single vector misses neighbours.

## Upstream
This fork starts from `ronboger/zerop` at commit 537e1ed (MIT). Upstream changed its license on 2026-12-25; nothing from
after that change is included here.
