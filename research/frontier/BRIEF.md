# zerop frontier: shared brief for every experiment agent

Goal of the project: a protein structure search that is the most compressed (target about 1 byte per
residue), the fastest and the most accurate version of "0p" (zerop, Boger & Doudna 2026), clearly beyond
what the upstream author plans. Upstream's plan is: store C-alpha as delta-int16 (6 B/res), amino acids
(1 B/res), fp16 512-D Stage-1 vectors (1024 B/entry) and recompute the 55-D per-residue descriptors on
the fly. Our earlier lossless store is 6.9 B/res on AFDB50 (4.3 CA + 0.5 aa/names + 1.9 SQ8 Stage-1).
Everything is tested on SCOPe40 (small, fast) but must scale to AFDB-sized databases (about 54 million
entries, mean length about 268; SCOPe40 has 11,211 domains, mean length 174). Always report per-residue
and per-entry costs separately and say what breaks at 54M entries. Be inventive, but measure.

How 0p works (stock engine, cpp/sw_fast_0p_mmap.cpp in the repo):
- Stage 1: cosine top-k (k=1000) on a 512-D vector per entry (pooled from descriptors; src/zerop/pool.py).
- Stage 2: Smith-Waterman where the cell score is cos-scale * dot(q_i, t_j) + shift + aa_weight*BLOSUM62,
  on 55-D unit descriptors per residue (src/zerop/features.py; stored int8, 55 B/res), score = fwd - rev.
- Stage 3 (--rescore3d): score * sqrt(lDDT * TM) from the alignment and the C-alpha coordinates.

Test bed (READ-ONLY, do not modify): $TESTBED
- zerop/            the repo checkout (Python package installed in venv; kernels in zerop/bin)
- venv/bin/python   numpy, scipy, scikit-learn, zerop
- harness/frontier.py   READ ITS DOCSTRINGS FIRST. load(), make_db(), search(), evaluate_tsv(), short().
- data/prep/        reference-featurized SCOPe40: set.coords.bin, set.feat.bin (float32 Nres x 55),
                    set.tier0.bin (N x 512), set.seg.bin, lookup.tsv (SCOP labels), domains.txt,
                    queries_sub.txt (fixed 2,000-query subset), db/scope40 (stock DB), db/q_sub
- data/scop/pdbx/   the PDB files (<domain>.pdb)
- baseline/         stock hits on the subset: sub_r3d1.tsv, sub_r3d0.tsv
Useful engine options: --cands-tsv FILE ("query<TAB>target" lines replace Stage 1), --dump-pre3d FILE,
--timing-json FILE, --prec fp32 with --feat-f32 FILE (float descriptors), --topk, --csls.
`sw_fast_0p_mmap compressca DB` writes upstream's delta-int16 CA file.

Baseline on the 2,000-query subset vs all 11,211 targets (ROC5 family / superfamily / fold; sens@FDR 1/5/10%):
- stock 0p with --rescore3d: 0.899 / 0.640 / 0.215 ; 0.151 / 0.412 / 0.476 ; 46.5 s on 8 niced threads
- stock 0p without rescoring: 0.881 / 0.596 / 0.180 ; 0.086 / 0.263 / 0.336 ; 13.8 s
- Foldseek 3Di+AA on all queries (earlier run, different query set): 0.860 / 0.580 / 0.146, 8.67 B/res
Use the subset ("sub") for sweeps and all queries ("all") only for one or two finalists.
A difference under about 0.005 ROC5 on the subset is noise (95% CI half-width is about 0.01).

Rules (hard):
- Work only inside your own directory exp/<your-name>/ under the test bed. Never write anywhere else.
- NEVER write to /tmp or any $HOME path. export TMPDIR=<testbed>/tmp/<your-name> (create it) for every
  command; pass dir= to Python tempfile; the harness sets TMPDIR for its own subprocesses.
- Run heavy commands at normal priority (no `nice`; user decision 2026-12-14) and at most 4 threads (OMP_NUM_THREADS=4,
  OPENBLAS_NUM_THREADS=4, threads=4 in harness.search). The machine is shared with a live production run.
- No GPU use at all. CPU only.
- Do not commit, push, or touch git. If you need to change C++, copy the source into your directory and
  build there (compile with PATH=/usr/bin:/bin so the system g++ 11 and ld are used; conda's ld breaks
  linking). zstd headers are in <testbed>/inc, lib /usr/lib/x86_64-linux-gnu/libzstd.so.1; OpenBLAS at
  /usr/lib/x86_64-linux-gnu/libopenblas.so.
- Never use ProteinGym data. Do not download large datasets; small tool downloads are fine.
- No label leakage: anything fitted or tuned with SCOP labels must be fitted on one half of the
  superfamilies and reported on queries from the other half. Unsupervised fitting (k-means, PCA) should
  also be checked for generalization by fitting on half the domains.
- Do not spawn further agents. Long commands: run them in the foreground with a generous timeout.
- Report honestly: separate measured from estimated; say what failed. Negative results are useful.

Deliverables: exp/<your-name>/RESULTS.md (tables with size in bits or bytes per residue and per entry,
ROC5 fam/sf/fold on the subset, time, and exactly how each number was produced) and the scripts that
produced it. Final message: under 350 words, the key numbers, the single best design point you found,
what you would try next, and what does not scale to 54M entries.
