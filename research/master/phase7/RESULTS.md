# Phase 7: one tool (status: prototype, 2026-12-15 2026-12-15)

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
