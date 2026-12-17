# Structure homology search for 1 B-structure databanks: hypotheses and tests

Owner request (2026-12-17): if we designed structure-homolog search from scratch, using what sequence alignment
learned (BLAST, PSI-BLAST, HMMER, MMseqs2, DIAMOND, Linclust) and what zerop showed (zero-parameter 55-D residue
descriptors, 512-D pooled vectors, SW + 3D rescoring), which hypotheses would we test for the GPU era and for
1 B structures? Tests live in `zerop_master/jobs/h1b_*`, code in `zerop_master/phase1/h1b_*.py`, results in
`zerop_master/e_review/h1b/` and the "1 B hypotheses (H-tests)" section of `e_review/SUMMARY.md`.

**Yardstick at 1 B** (mean length 262, so 1 B/res = 262 GB):
- disk B/res;
- hot bytes per entry (whatever must sit in GPU/host RAM for the first pass);
- ms/query as N grows;
- accuracy at a fixed compute budget.

Measured references at 7.5 M:

| system | disk B/res | hot bytes per entry |
|---|---|---|
| ours (current) | 12.1 | ~1.8 KB |
| Foldseek | 9.06 | — |
| Foldseek-GPU | 11.08 | — |
| zerop v2 diag | 17.9 | — |
| 64-byte codes (S3) | — | 64 B; 0.03 ms per 1 M entries scanned |

| # | hypothesis | lineage | prediction | falsifying test | 1 B metric | status |
|---|---|---|---|---|---|---|
| H1 | **Store minimal, recompute on GPU.** Search is limited by memory bandwidth and capacity, not FLOPs. Features and vectors recomputed from compact coordinates beat stored ones. | zerop v2 on-the-fly 55-D; reference-free genome compression; "compute is cheap, bytes are not" | disk B/res falls to coordinates + sequence (≈ 3–6) with no accuracy loss; recompute fits inside the 3D stage's time | X1–X4 (byte-reduction jobs, other fork) | B/res, ms/query | documented here, tested by the X jobs |
| H2 | **Reference-based (compressive) storage.** Members of a structural family are coded as residuals to an already-stored superposed relative, so B/res *falls* with N. | CRAM / reference-based sequence compression; Linclust; compressive acceleration (Loh, Baym, Berger 2012) | bits per residue shrink as N grows (closer references); at 1 B well under DPCM coordinates | **T4**: 2,000 entries coded against their nearest neighbour inside 0.5 / 2 / 7.5 M at 0.1 / 0.2 / 0.5 Å error | B/res vs N | queued / running |
| H3 | **Cluster-first search.** Cost scales with the number of clusters, not entries. | IVF / FAISS; MMseqs2 cluster-profile search; AFDB clusters | scanned fraction can drop with N at equal recall | S2 (done): at 7.5 M, 2.3 % scanned = flat recall. Extension: triangle-inequality expansion | ms/query vs N | partly done (S2) |
| H4 | **Profiles / pseudo-relevance feedback in vector space.** PSI-BLAST and HHblits showed iterated profiles gave the largest sensitivity jump in sequence search. | PSI-BLAST, HHblits, Rocchio (IR) | q' = l2(q + β · mean of top-m hit vectors) raises superfamily / fold sensitivity at zero bytes and one extra vector scan; β, m chosen on DEV | **T1**: SCOPe TEST ROC5 with paired CIs vs M2 and v2 diag+3D; CATH q1000 + unseen | accuracy at equal bytes; +1 scan | DEV done, full pipeline queued |
| H5 | **Database-side kNN graph, 2-hop expansion.** Transitive homology: a target the query misses is often a neighbour of one it finds. | intermediate-sequence search, MMseqs2 cascaded clustering, HNSW | at a fixed candidate budget, half flat + half graph beats all flat | **T5**: 0.5 M, k = 50 graph in M2 space, recall at budget 1k / 3k / 10k | recall at budget; +200 B per entry for the graph | done |
| H6 | **Alignment at tensor-core speed.** Per-residue similarity as one fp16 matmul plus a diagonal-band score (no DP) ranks nearly like SW, at matmul throughput. | BLAST / Foldseek ungapped diagonal prefilter; tensor cores; FlashAttention-style tiling | band score ≈ SW ranking (ROC5 within ~0.01); as a pre-filter (3k → 1k) it matches SW at K 2k | **T2**: band vs SW-only vs SW+3D on M2's top-1,000; band 3k → 1k → SW+3D | pairs/s, ROC5 | queued |
| H7 | **Spaced seeds on a reduced structural alphabet, GPU double index.** Work grows with seed hits, not N. | BLAST two-hit, PatternHunter spaced seeds, DIAMOND double indexing, MMseqs2 k-mer + diagonal; zerop v2 diag prefilter | sub-linear time vs N at equal recall | (not built: v2 diag already measured: ~10.7 B/res index, slower than our middle stage at 0.5 M) | index B/res, ms/query vs N | documented |
| H8 | **Multi-vector late interaction.** Fragment or domain vectors per chain (ColBERT-style MaxSim) for local and multi-domain homology in full-length AFDB chains. | ColBERT; domain parsing (Chainsaw, Merizo) | better recall for multi-domain queries at a few × 64 B per entry | (not built this round) | hot bytes per entry, recall on multi-domain | documented |
| H9 | **N-independent statistics.** A per-query extreme-value tail fit of Stage-1 scores gives E-values that transfer across N. Fixed-K recall must fall with N, because true homologs outgrow K, so the scaling metric needs redefining. | Karlin–Altschul / Gumbel statistics, HMMER E-values | (a) true homologs per query grow ∝ N; (b) tail fit calibrated; (c) a fit at 0.5 M predicts counts at 7.5 M | **T3**: exhaustive truth counts at 0.5 / 5 / 7.5 M; split-half calibration on SCOPe; 0.5 M → 7.5 M transfer | ceiling P/R@K vs N; E-value calibration | done |

## Notes on design choices
- Every test keeps the database side untouched or reports its added bytes. All selection happens on DEV folds or
  needs no labels. TEST and CATH are evaluation only.
- **H4 and H5** spend extra compute on the *query* side or once offline. They are the natural "1 B" trade: bytes are
  the binding constraint, while query-side compute is cheap on GPUs.
- **H6** matters for the middle stage at 1 B: if a matmul band score can replace DP for the first 3k–10k candidates,
  the SW stage shrinks to the final 1k.
- **H9** decides how scalability should be reported. If true homologs per query grow ∝ N, P@1000 and R@1000 at fixed
  K are not comparable across N. Report ceilings and recall at K ∝ N.
