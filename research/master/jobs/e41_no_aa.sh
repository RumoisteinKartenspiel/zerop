#!/bin/bash
# E41 (2027-01-01): are amino acids needed? The same 10,000 candidates per query (GPU string scan, which uses the 3Di strings only) aligned with 3Di letters alone (--alignment-type 0) instead of 3Di + amino acids,
# then listed by the alignment score and ranked in 3D on the original traces as in E40. usage: e41_no_aa.sh A|B
set -u; S=$1; W=/home/noahh/frontier_testbed/zerop_master; B=/home/noahh/frontier_testbed/ram_backup/zerop_master; X=/dev/shm/zp/aa_$S; O=$W/e_review/nm/e41; mkdir -p $X $O; export CUDA_VISIBLE_DEVICES="" TMPDIR=$X
FS=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; Q=$B/fs_scope/db; D=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50; P=/home/noahh/frontier_testbed/env/bin/python
$P - $B/e24/aln$S.tsv $Q.lookup $D.lookup $D.index $X <<'PY'
import sys
a, ql, dl, di, X = sys.argv[1:]; rows = [l.split("\t", 2)[:2] for l in open(a)]; sk = {l.split("\t")[1].replace(".pdb", ""): int(l.split("\t")[0]) for l in open(ql)}; want = {t for _, t in rows}; idx = {int(l.split("\t", 1)[0]) for l in open(di)}; ak = {}
for l in open(dl):
    k, n, _ = l.split("\t", 2)
    if n in want and int(k) in idx: ak[n] = int(k)
for part in ("scope", "afdb"):
    r = sorted((sk[q], (ak if part == "afdb" else sk)[t]) for q, t in rows if t.startswith("AF-") == (part == "afdb")); open(f"{X}/{part}.tsv", "w").writelines(f"{q}\t{t}\t0\t0\n" for q, t in r); print(part, len(r), "of", len(rows))
PY
for ty in 0 2; do : > $X/all$ty.tsv; for p in scope afdb; do [ $p = scope ] && T=$Q || T=$D
  $FS tsv2db $X/$p.tsv $X/pref_$p$ty --output-dbtype 7 -v 1; nice -n 5 $FS structurealign $Q $T $X/pref_$p$ty $X/aln_$p$ty --alignment-type $ty --sort-by-structure-bits 0 -a 1 -e inf --threads 40 -v 1 || exit 1
  $FS convertalis $Q $T $X/aln_$p$ty $X/o_$p$ty.tsv --format-output query,target,qstart,tstart,cigar,bits --threads 40 -v 1 || exit 1; sed 's/\.pdb//g' $X/o_$p$ty.tsv >> $X/all$ty.tsv; done
sort -s -k1,1 --parallel=8 -S 4G $X/all$ty.tsv > $X/aln$ty.$S.tsv
nice -n 5 $W/phase3/rs/tmr $B/h_codec/db/exact/raw.coords.bin $X/aln$ty.$S.tsv $X/rank$ty.$S.tsv 40 2 3000 1 /dev/shm/zp/exact.coords.bin $B/h_codec/db/exact/raw.coords.bin; done
date -Is > $O/RANK_DONE_$S
