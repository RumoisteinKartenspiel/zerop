# Third-Party Notices and License Inventory

`zerop` itself is released under the MIT License (see `LICENSE`). It contains no GPL-licensed
code. Bundled reference artifacts and some runtime dependencies carry third-party terms, listed
below.

## 1. 3D rescoring (`--rescore3d`)

Every CPU and GPU build includes 3D rescoring (`score = (fwd - rev) * sqrt(lDDT * TM)`). No
third-party source is compiled or linked for it, and no build option pulls in TM-align or
Foldseek. Earlier pre-release builds had an optional `-DZEROP_WITH_TMALIGN=ON` mode that compiled
Foldseek's TM-align (GPL-3.0); that mode and all code derived from it have been removed.

## 1b. Kernel source provenance (`cpp/`)

The CPU kernels (`cpp/sw_fast_0p_mmap.cpp`, `cpp/sw_fast_0p.cpp`, `cpp/sw_gotoh_t548_aln.cpp`,
`cpp/sw_gotoh_iter2.cpp`, `cpp/sw_gotoh_mm_aln.cpp`, `cpp/cplx_lddt_rescore.cpp`), the shared
headers (`cpp/zerop_tm.h`, `cpp/zerop_tm_mit.h`) and the GPU kernel (`cpp/sw_fast_0p_gpu.cu`)
were reviewed function by function against Foldseek, MMseqs2 and TM-align. The result is listed
below.

**Independent implementations of published algorithms (MIT):**

- TM-score of a fixed alignment, CPU (`cpp/zerop_tm_mit.h`, namespace `zptm`, used by every CPU
  kernel for `--rescore3d` and `--vec3d`) and GPU (`cpp/sw_fast_0p_gpu.cu`, namespace `mtm`, one
  warp per alignment). Written from the published method descriptions only:
  - superposition: B. K. P. Horn, *J. Opt. Soc. Am. A* 4:629-642 (1987), unit-quaternion
    closed form solved with cyclic 4x4 Jacobi rotations (always a proper rotation, det R = +1);
  - score and search: Y. Zhang & J. Skolnick, *Proteins* 57:702-710 (2004) (TM-score, d0(L)) and
    *Nucleic Acids Res.* 33:2302-2309 (2005) (fragment-seeded superposition search with
    iterative distance-cutoff refinement, search-time d0 and the d8 cutoff).

  Constants the papers leave open (start stride, refinement rounds, cutoff offsets, widening step,
  normalization length) were set by black-box comparison of per-pair outputs, not by reading or
  translating TM-align or Foldseek source.
- Gotoh affine-gap local Smith-Waterman (Gotoh, *J. Mol. Biol.* 1982): scalar `gotohAffineSW` and
  traceback in the `sw_gotoh_*` kernels.
- Farrar striped SIMD Smith-Waterman (Farrar, *Bioinformatics* 2007): the AVX2/VNNI int8/int16
  `farrar_*` passes and traceback in `sw_fast_0p_mmap.cpp` and `sw_fast_0p.cpp`. These are signed
  int16 kernels with their own lazy-F loop and tie-breaking. They share the algorithm, not code,
  with Foldseek's `StructureSmithWaterman` and MMseqs2/SSW's `StripedSmithWaterman`.
- CA-only lDDT (Mariani et al., *Bioinformatics* 2013): `aln_lddt`, `aln_lddt_stock_soa`,
  `aln_lddt_csr_avx2`, the CUDA `lddt3d_warp`, and all of `cplx_lddt_rescore.cpp`. These are
  O(K^2) pair loops (or a CSR neighbor graph). Foldseek's `LDDT.cpp` uses a spatial grid instead.
  The conventions match (15 A inclusion radius, 0.5/1/2/4 A thresholds, per-residue
  normalization).
- Kabsch/Horn superposition for the `--dump-aln` RMSD/TM diagnostics (`kabschPathMetrics`,
  quaternion plus Jacobi eigen-solver) in the `sw_gotoh_*` kernels.
- Stage-1 512D retrieval, the on-disk database format, and in `cpp/sw_fast_0p_gpu.cu` the CUDA
  Stage-1, Stage-2 SW and Stage-3 lDDT/TM-score.

**Adapted from MMseqs2 (MIT, compatible):**

- `comp_bias_int8` adapts MMseqs2 `SubstitutionMatrix::calcLocalAaBiasCorrection` (window 40).
- `build_stock_submat` and the `PROBM`/`PBACK_RAW` tables reconstruct BLOSUM62 log-odds following
  MMseqs2 `SubstitutionMatrix`/`BaseMatrix` and the data in MMseqs2's `blosum62.out`
  (lambda = 0.34657).
- These are present in every search/alignment kernel (`sw_fast_0p_mmap.cpp`, `sw_fast_0p.cpp`,
  `sw_gotoh_t548_aln.cpp`, `sw_gotoh_iter2.cpp`, `sw_gotoh_mm_aln.cpp`) and in
  `sw_fast_0p_gpu.cu`. `cplx_lddt_rescore.cpp` contains no MMseqs2-derived code. MMseqs2 notice:

  > The MIT License (MIT). Copyright (c) 2024 The MMseqs2 Development Team.
  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software
  > and associated documentation files (the "Software"), to deal in the Software without
  > restriction, including without limitation the rights to use, copy, modify, merge, publish,
  > distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
  > Software is furnished to do so, subject to the following conditions: The above copyright
  > notice and this permission notice shall be included in all copies or substantial portions of
  > the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
  > PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
  > LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
  > OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
  > DEALINGS IN THE SOFTWARE.

## 1c. Compact gallery store (`zerop_compact`)

`zerop_compact` is an optional tool (`cpp/zerop_compact.cpp`, `cpp/zerop_compact_dbw.cpp`,
`cpp/zerop_compact_gpu.cu`). It is built only when zstd and a BLAS are found.

**Own code (MIT):** the featurizer and the pooling in these files are ports of this repository's
`src/zerop/features.py` and `src/zerop/pool.py`.

**Adapted from ryg_rans (CC0 1.0, public domain):**

- `rans_put` / `rans_adv` in `cpp/zerop_compact.cpp` follow the byte-wise rANS coder of ryg_rans
  by Fabian "ryg" Giesen (https://github.com/rygorous/ryg_rans). ryg_rans is dedicated to the
  public domain under CC0 1.0:

  > To the extent possible under law, Fabian Giesen has waived all copyright and related or
  > neighboring rights to ryg_rans.

**Adapted from NumPy (BSD-3-Clause):**

- `pw_sum` in `cpp/zerop_compact.cpp` and `pw_sumsq` in `cpp/zerop_compact_gpu.cu` are ports of
  NumPy's `pairwise_sum` (`numpy/core/src/umath/loops_utils.h.src`). They keep NumPy's float32
  summation order, so the recomputed descriptors match `features.py`. NumPy notice:

  > Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
  >
  > Redistribution and use in source and binary forms, with or without modification, are
  > permitted provided that the following conditions are met:
  >
  > * Redistributions of source code must retain the above copyright notice, this list of
  >   conditions and the following disclaimer.
  > * Redistributions in binary form must reproduce the above copyright notice, this list of
  >   conditions and the following disclaimer in the documentation and/or other materials
  >   provided with the distribution.
  > * Neither the name of the NumPy Developers nor the names of any contributors may be used to
  >   endorse or promote products derived from this software without specific prior written
  >   permission.
  >
  > THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
  > OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
  > MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
  > COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
  > EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
  > GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
  > AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  > NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
  > OF THE POSSIBILITY OF SUCH DAMAGE.

**Linked, not bundled:** `zerop_compact` links against the libraries below. None of their source
is in this repository. Anyone who redistributes a `zerop_compact` binary must include their
notices.

- Zstandard (`libzstd`), BSD-3-Clause, Copyright (c) Meta Platforms, Inc. and affiliates.
- A CBLAS implementation, for example OpenBLAS (BSD-3-Clause).
- CUDA builds only: cuBLAS and the CUDA runtime, under the NVIDIA CUDA Toolkit EULA.

## 2. Substitution Matrix (`cpp/blosum62.inc`)

Contains the standard BLOSUM62 amino-acid substitution matrix (Henikoff & Henikoff, *PNAS* 1992).

## 3. Reference Structures and Classification Metadata

- `tests/data/*.ent`: Five SCOPe/ASTRAL domain coordinate files derived from the Protein Data Bank
  (Chandonia et al., *Nucleic Acids Res.* 2019), used strictly for regression and parity tests.
- Optional web server deployments (`webapp/build_meta.py`) may index SCOPe40 v2.01 (ASTRAL/SCOPe)
  and CATH S40 v4.3.0 and v4.2.0 classification metadata (using v4.2.0 as fallback for legacy
  domain IDs; CATH Protein Structure Classification Database, Sillitoe et al., *Nucleic Acids Res.*
  2021, licensed under CC-BY-4.0; `https://www.cathdb.info/wiki/doku/?id=wiki%3Asite_notice`;
  converted by `webapp/build_meta.py` from official CATH domain/name lists into JSON lookup records).

## 4. Web UI Frontend Dependencies (`webapp/static/`)

The optional web UI loads `3Dmol.js` (`3dmol@2.4.2`, BSD-3-Clause) from jsDelivr CDN at runtime.

The web UI (`webapp/static/index.html`) also loads the Inter and JetBrains Mono typefaces from Google
Fonts (`fonts.googleapis.com` / `fonts.gstatic.com`) at runtime. Both fonts are licensed under the
SIL Open Font License 1.1. Browsers that load the page send requests to Google's font servers.
No font files are bundled in this repository.
