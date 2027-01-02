# Large experiments, 2 January 2027: what is run and which result sinks which claim
Written before any result below was seen, except the pilot (2,000 queries) that set the candidate limit.
Versions: 0p-Atlas v1 (Zenodo 25535517, CC BY 4.0), preprint of 7 December 2026 (CC BY), zerop code of 17 December 2026 (b369db8, MIT). The later code is under a licence that excludes Claude; it was not read or run. The comparison says so.

A. All against all of 3,725,575 AFDB-cluster representatives (10,000 candidates, string alignment, TM-score on the coarse trace)
 A1 compute: wall time, GPU h and CPU h from the logs. Claim "larger than 0p-Atlas" only if all 373 chunks are ranked.
 A2 correctness: exact TM-align on original coordinates for a random sample of reported pairs (TM >= 0.5 by the longer chain). Sunk if < 90 % are confirmed at >= 0.45.
 A3 completeness, on proteins present in both: share of 0p-Atlas pairs (confirmed by TM-align at >= 0.5) that we report, and the reverse. Their list stops at 32 per protein; the reverse number is therefore only given for pairs that would rank in their first 32.
    "More complete" is claimed only if our share of their confirmed pairs exceeds their share of ours under the same limit of 32 on both sides.
 A4 families: same gate as theirs as far as defined (min TM >= 0.55, length ratio >= 0.75, coverage >= 0.75). Count, size, share without any annotation. Number of families is not a quality measure.
B. Alignments against 0p-MSA (the alignments shipped for 18,950 families)
 All families with >= 3 members whose members are all in our data with the same sequence. msta, FoldMason, FAMSA, 0p-MSA on the same members, same pairs. Primary: F1 against residue pairs on which TM-align and Foldseek agree, mean per family, paired over families.
 "More accurate than 0p-MSA" only if the 95 % interval of the paired difference is above 0; a loss is reported in the abstract's terms. Strata: family size, sequence identity.
C. Same re-ranking for every tool (referee M1): already decided, the accuracy advantage over re-ranked Foldseek and zerop v2 is gone and is not claimed.
D. Fair test of --focus: the same msta family core, other members added by mafft --add or FAMSA profile; scored on family-hit pairs only. "--focus is more accurate" stays only if it beats these.
E. Publish / do not publish: a paper is recommended only if at least one headline claim survives with the fair baseline.

## Notes added while the runs were going (2 January 2027, 10:45 UTC)
- A3, pilot: under TM-score by the longer chain we report more of the joint pairs than 0p-Atlas (0.75 against 0.45 at TM >= 0.5). The judge uses the quantity we rank by. With a local judge (LDDT >= 0.5, half of the longer chain aligned) the order is reversed within noise (0.47 against 0.50, difference per query -0.70 [-1.63, +0.23]), and 0p-Atlas finds a partner for more queries under every judge except TM >= 0.6, where it is equal (b3_control.py).
  Consequence: "more complete than 0p-Atlas" may be written only as "more pairs of similar global shape", next to the LDDT result and the number of queries with a partner. It may not be a headline.
- msta settings were frozen in FoldFusion commit fb664b2 before any test set was scored with them.
- C. E2/E4 (c1_fulllen.py), E3 (c2_codecs.py): definitions are in the headers, written before the runs.
