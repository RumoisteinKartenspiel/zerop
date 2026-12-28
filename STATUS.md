# Status of this fork (2026-12-28)

Work branch `frontier-engine` (same commit as `main`). Paper draft: `paper/html/paper.html`; search code: `rescore3d/`.

## What exists
- Search without feature computation: Foldseek string search, then TM-score ranking on a coarse C-alpha trace.
- Compact database: 1.56 B/residue on disk, loader in `rescore3d/zload.cpp`.
- At 7.5 M entries: about 0.23 s per query, precision at depth 1,000 of 0.780 (set A) and 0.796 (held-out set B).

## Where it stands against zerop v2
With 10,000 candidates zerop v2 is as precise as this search at depth 1,000 (0.794 and 0.804 against 0.780 and 0.796; no
significant difference) and finds more SCOPe superfamily members. This search is smaller (1.56 against 17.9 B/residue),
faster (0.23 against 0.84 s per query) and finds more of the 100 nearest neighbours among its first 100 hits.

On domain benchmarks zerop v2 with 10,000 candidates is more accurate than both of our rankings at superfamily level: SCOPe40
test folds 0.686 against 0.640 (family ranking) and 0.597 (TM-score), CATH S40 0.733 against 0.718 and 0.661 (ROC5).

## What is missing
1. **Memory** is not reduced: strings are unpacked to one byte per residue.
2. **No search at 1 billion entries**; scan time is measured up to 150 million, accuracy there is unknown.
3. Data and code availability, authors and title.

## In progress (2026-12-28)
1. Decode on the GPU: works, result lists identical to the CPU version (`rescore3d/zdec.cu`). Times so far only from a loaded machine.
2. 3Di scan with 5 bits per residue in GPU memory: works at 7.5 million entries with identical candidate lists, 1.58 instead of
   2.29 GB and 3 % more time (busy machine). Still a patch to the scan library, not part of the search command.
3. End-to-end run on the full AFDB50: queued. Only about 66 % of its C-alpha records can be used (download limit), the first
   ones of the archive, so it covers about 44 of 66.7 million entries and is not a random sample.
4. Domain-level vectors: tested. One vector per chain finds 39 % of the 100 nearest neighbours among 10,000 candidates, extra vectors
   for each structural domain 66 %, for equal-length pieces 54 %, the string scan 82 %. Averaging over domains explains most of the
   loss, but vectors stay behind the string scan.

## Upstream
This fork starts from `ronboger/zerop` at commit 537e1ed (MIT). Upstream changed its license on 2026-12-25; nothing from
after that change is included here.
The comparisons with zerop v2 run its commit b369db8 (2026-12-17, MIT), from before that change; its code is not part of this fork.
