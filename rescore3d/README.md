# 3D rescoring on the compact database

- `zresc.cpp`: the ranking step of the paper. Reads the string alignments of Foldseek (search without C-alpha files, `-a`), decodes the coarse trace of each hit, superposes, realigns the best 3,000, writes the best 1,000.
- `zload.cpp`: `pack` compresses the 3Di strings into the store (`.z3d`), `load` unpacks strings and indexes into memory in the form that Foldseek opens. `zcheck.py` compares them with Foldseek's own database.
- `tmcore.h`: TM-score superposition (iterated weighted least squares) and TM-align's dynamic programming by antidiagonals.
- `tmr.cpp`: the prototype that reads alignments as text; used for the comparison with exact coordinates.
- `key2id.py`: map from Foldseek keys to entries of the compact store. `e24_eval.py`: accuracy on query sets A and B. `zr_e24_time.sh`: timing job.

Build (`zresc.cpp` includes the decoder `h_codec/src/zcodec.cpp`; adapt the path):

    g++-12 -O3 -march=native -ffast-math -std=c++17 -fopenmp zresc.cpp -o zresc -lzstd
    g++-12 -O3 -march=native -std=c++17 -fopenmp zload.cpp -o zload -lzstd

Ranking: `ZRESC_RANK=tm` (default, similar shape), `bgeo` (family ranking of the paper: bits x TM-score x sqrt(Lq / Lt)); a comma list writes one file per ranking. Domain benchmarks: `bench.sh`, `modes.sh`, `e25_eval.py`.

GPU decode: `zresc.cpp` compiled with `-DZRESC_CUDA` together with `zdec.cu` (`build_gpu.sh`) decodes the traces on the GPU, in batches, while the CPU threads superpose and realign. Its result lists are identical to those of the CPU version.
