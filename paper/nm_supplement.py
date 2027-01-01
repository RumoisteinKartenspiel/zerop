"""Supplementary Information of the search paper: 4 notes and 8 tables (rewritten 2026-12-22). Dropped from the earlier version, data stay in data/: CPU timing on a
shared machine, false-discovery calibration, tool modes of the earlier engine, the 0.5-million hold-out (superseded by Extended Data Table 5c), the 55-million scan
(superseded by Extended Data Table 7d), development figures."""


def supplement(md, code, SETUP, LOAD, tab):
    return [md("# Supplementary Information"), SETUP, LOAD,
    md("""## Supplementary Note 1. Programs and hardware

All runs used one server with NVIDIA A40 GPUs (48 GB) and an AMD EPYC 7643 host that is shared with other users. A GPU timing was started only when no other program was on the GPU, except where a table says otherwise. Versions are in Supplementary Table 1."""),
    code(r'''show("### Supplementary Table 1. Programs\n\nCommits of the public repositories.")
display(pd.DataFrame([["zerop v1", "71130bf", "Extended Data Tables 1 and 3, Supplementary Tables 2 and 8; exhaustive search for the reference pool"], ["zerop v2", "b369db8", "GPU diagonal prefilter and 3D rescoring; all other comparisons"], ["Foldseek (CPU)", "d609cff", "exhaustive searches and domain benchmarks"],
 ["Foldseek-GPU", "da3e122", "--gpu 1 --gpu-server 1 --threads 16 -a; default, -e inf, and --max-seqs 10000 -e inf; with and without the C-alpha files"], ["TM-align", "as built into Foldseek (tmalign)", "TM-scores of all references at 7.5 million entries"]], columns=["program", "version", "use"]))'''),
    md("""## Supplementary Note 2. What is fitted, and on which data

- *Projection of the 3Di 3-mer vector, rotation of the binary codes, supervised metric:* 3,388 domains of the SCOPe development folds. No query of any table with test folds, and none of the 600 queries at 7.5 million entries, comes from these folds.
- *Projection to 256-byte rerank vectors:* a principal component analysis of the development domains and 100,000 random entries of the searched database, without labels.
- *Weights* (0.5 for the 3-mer vector, 0.5 for the hub correction) and the numbers of candidates: chosen on SCOPe. Some were first chosen on all SCOPe40 queries, before the split into development and test folds existed, so the SCOPe results of the vector may be slightly optimistic. CATH was not used for any choice.
- *Tables of the coordinate codec:* SCOPe development domains for SCOPe, and 30,000 AlphaFold entries outside the benchmark set for AlphaFold.
- *3Di alphabet and its substitution matrix:* taken from Foldseek[@foldseek], which trained them on its own data.
- *Hub correction[@csls]:* uses only the similarities within the database. At 7.5 million entries they are estimated from a sample of 20,000 entries.

The search of this paper uses only the 3Di alphabet and matrix from Foldseek, and the codec. The other parts belong to the vector, which it does not use. Supplementary Table 3 shows what each part of the vector contributes."""),
    md("""## Supplementary Note 3. The CATH query sample

The 1,000 CATH queries of the zerop preprint[@zerop2] (263 topologies) are not public. Our uniform random sample (273 topologies) gives lower absolute values for every tool. We drew 10,000 random samples of 1,000 queries from
runs with all queries, and none reached the published level, while the published differences between tools lie within the range of the samples. The published sample was therefore probably selected in a way that we do not know. A lower limit on query length of 100-120 residues
reproduces the published level of Foldseek but not the other values. Comparisons between tools on our sample are not affected. All settings are in Supplementary Table 8."""),
    md("""## Supplementary Note 4. Attempts to improve the vector as first stage

At 7.5 million entries the vector misses most of the nearest neighbours. We tried the following changes.

- *Hub correction and 3Di 3-mers* raise the recall of SCOPe members at every database size, but recall still falls steeply with size (Supplementary Table 5).
- *Shorter codes in front of the 32-byte code* reduce the bytes that are scanned from 32 to 12 per entry with a loss of recall of at most 0.010. They make the scan faster but not better (Supplementary Table 6).
- *Query expansion*, the average of the query with its five best hits, changes recall by at most 0.006 (Supplementary Table 6).
- *A supervised metric* raises the share of neighbours at 10,000 candidates from 39 % to 48 % with uncompressed vectors (Extended Data Table 5). It needs labels, and it stays far below the 3Di scan.
- *Part of the apparent loss is not real.* When recall is counted by SCOPe labels, unlabelled AlphaFold entries that are similar to the query push labelled ones down the list. Up to 36 % of the first 1,000 entries are of this kind. Removing them raises
  superfamily recall from 0.39 to 0.45 (Supplementary Table 7), so most of the loss remains. This is why the main text counts neighbours by TM-score and not by label."""),
    tab("si_alignment.csv", "### Supplementary Table 2. Accuracy of pairwise alignments\n\nMeans with 95 % intervals over pairs. F1: exact residue pairs. Precision within 4 residues: predicted pairs at most 4 positions from a reference pair. TM-score[@tmscore] and LDDT[@lddt] are computed from the predicted pairs. Foldseek: exhaustive search."),
    tab("si_scope_parts.csv", "### Supplementary Table 3. Contribution of the parts of the vector on SCOPe40 test folds\n\nROC5 with 95 % intervals, 7,814 queries, 1,000 candidates unless stated, exact coordinates. Last three columns: paired difference from zerop v2 (GPU + 3D). The gain over zerop v2 disappears when the 3Di string is replaced by a string without learned letters."),
    tab("si_codec.csv", "### Supplementary Table 4. Size and error of the coordinate codec\n\nBits are entropies of the coded symbols. Last column: size for an entry of 268 residues including names and offsets. The search uses a step of 0.45 Å."),
    tab("si_embedding_scale.csv", "### Supplementary Table 5. Recall of SCOPe members by the vector as the database grows\n\nShare of the members of the query's family, superfamily (without family) and fold (without superfamily) among the first 1,000 entries. Uncompressed vectors, queries from test folds. AlphaFold entries that are true relatives count as wrong, so the values are lower limits."),
    tab("si_cascade.csv", "### Supplementary Table 6. Cascades of codes and query expansion at 7.5 million entries\n\nRecall of SCOPe members, 7,814 queries. Bytes per entry: 1 byte per entry is enough for the hub correction in the timed version (33 bytes in total); these runs used 4 bytes in cascades."),
    tab("si_homologs.csv", "### Supplementary Table 7. Similar structures without a label among the first 1,000 entries\n\n300 queries. Similar: TM-score of at least 0.5 normalised by the shorter chain, computed by zerop. Recall of SCOPe members in the first 1,000 entries, as counted and after removal of the similar unlabelled entries."),
    code(r'''show("### Supplementary Table 8. CATH S40, all settings of zerop v1 and Foldseek\n\nROC5, 1,000 queries of our sample.")
c = pd.read_csv("data/tab0_cath_baselines.csv"); c = c[c.metric.str.startswith("ROC5_excl") & c.benchmark.str.contains("1,000-query")]
t = c.pivot_table(index="method", columns="metric", values="value", aggfunc="first").round(3).reset_index(); t.columns = ["setting", "homologous superfamily", "S35 family", "topology"]
t["setting"] = t.setting.str.replace("0p", "zerop v1").str.replace("3D-rescored", "rescored in 3D").str.replace("matched-kq", "with Foldseek's number of candidates").str.replace("+sequence", "with sequence", regex=False)
display(t[["setting", "S35 family", "homologous superfamily", "topology"]])''')]
