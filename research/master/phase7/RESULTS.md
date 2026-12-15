# Phase 7: one tool (status: working tool, WCCN default; 2026-12-15 22:10)

`scripts/zerop_fe.py` (Python driver around three compiled programs, all in this branch):

    zerop_fe.py build FSDB OUTDIR [--w 0.5] [--csls-k 50] [--threads 16]
    zerop_fe.py search QUERY_FSDB OUTDIR HITS.tsv [--mode fast|default|sensitive] [--calibrate] [--timing-json F]

- Input is a Foldseek DB (`foldseek createdb` of PDB/mmCIF; works on Cα-only input; 3Di from Cα only costs nothing
  in recall, phase 1 note). `build` writes the compact store (`cpp/zerop_compact.cpp`, 1.8 B/res codec is phase 5's
  separate store and not yet wired in), the 0PDBv4 search DB, the 3Di vectors (`cpp/zerop_z3.cpp`, model fitted on
  SCOPe40 DEV folds and shipped) and the hubness term r_t. SCOPe40 (11,211 entries): 12.7 s (measured).
- `search` builds the query DB and vectors, then runs `cpp/zerop_fe_gpu.cu` with Stage 1 = cos(t0) + 0.5 cos(z3)
  − 0.5 r_t, shortlist 500 / 1000 / 2000 (fast / default / sensitive), rescoring gate 35, fast TM.
- `--calibrate` appends P(true homolog) and the estimated FDR of the list cut at each hit (phase 6 model).
- Tests: `tests/test_zerop_z3.py` (C++ 3Di vectors = Python reference, cosine > 0.999 on 500 entries) and `tests/test_zerop_fe.py` (8 unit tests pass: r_t against brute force, mode/flag forwarding, calibration
  columns, Foldseek length reader; one end-to-end test on 300 SCOPe entries runs in the queue job p7_tool_test).

Open: end-to-end timing and accuracy per mode from p7_tool_test (pending); CPU-only search path (the upstream CPU
engine accepts our candidate lists, phase 8 job p8_cpu16_ours); reading the phase-5 1.8 B/res store directly
(needs the descriptor-only GPU path, phase 5 section 10); a single compiled binary instead of the Python driver.

## WCCN Stage 1 + in-engine final-z3 as the tool default (measured 2026-12-15 22:06, A40 GPU 6 alone; `jobs/p7_tool_wccn2.sh`)

`zerop_fe.py build --metric wccn` (now the default) whitens the summed Stage-1 vector with the DEV-fitted WCCN matrix;
`search` passes the original z3 vectors to the final-score term through engine v6 `--final-z3-vecs` (an earlier
version rescored in Python and added ~65 s per run; replaced). SCOPe40, all 11,211 queries, ROC5 exclusive:

| Mode | engine ms/query | all queries (in-sample for DEV queries) | all, 2-fold cross-fitted (phase 4) | TEST |
|---|---|---|---|---|
| fast (K500) | 2.74 | 0.920 / 0.684 / 0.247 | 0.919 / 0.679 / 0.246 | 0.915 / 0.670 / 0.222 |
| default (K1000) | 4.08 | 0.924 / 0.692 / 0.249 | 0.923 / 0.691 / 0.249 | 0.920 / 0.681 / 0.225 |
| sensitive (K2000) | 6.46 | 0.925 / 0.694 / 0.250 | 0.925 / 0.694 / 0.250 | 0.921 / 0.686 / 0.225 |

Against the summed-vector tool (2.78 / 4.17 / 6.79 ms; TEST 0.904/0.653/0.218, 0.915/0.674/0.223, 0.920/0.683/0.225)
WCCN is as fast and better on TEST at every K (largest at K500: +0.011 / +0.017 / +0.004). Wall time per run including
query preparation (9 s for 11,211 queries) and process start: 40 / 56 / 82 s. Unit tests and the end-to-end test
(300-entry subset, `ZEROP_FE_IT`) pass with the new default. `--metric sum` keeps the old behaviour.
