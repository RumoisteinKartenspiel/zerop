#!/bin/bash
# Foldseek d609cff on SCOPe40 (all 11,211 files), 16 threads, modes x 2 repeats; records in phase0/foldseek/
set -eu
FS=/home/noahh/programs/foldseek/bin/foldseek; W=/home/noahh/frontier_testbed/zerop_master/phase0/foldseek; S=/dev/shm/zerop_master/fs_scope
mkdir -p $W $S
if [ ! -s $S/db.index ]; then $FS createdb /home/noahh/frontier_testbed/data/scop/pdbx $S/db.tmp --threads 16 > $W/createdb.log 2>&1
  for f in $S/db.tmp*; do mv $f ${f/db.tmp/db}; done; fi
[ -s $S/idx.idx ] || { $FS createindex $S/db $S/idxtmp --threads 16 > $W/createindex.log 2>&1 || true; }
run() { # tag, rep, args
  tag=$1; rep=$2; shift 2; rec=$W/${tag}_$rep.json; [ -s $rec ] && { echo skip $tag $rep; return; }
  rm -rf $S/tmp_$tag $S/aln_$tag*; t0=$(date +%s.%N)
  $FS search $S/db $S/db $S/aln_$tag $S/tmp_$tag --threads 16 -a "$@" > $W/${tag}_$rep.log 2>&1
  t1=$(date +%s.%N)
  $FS convertalis $S/db $S/db $S/aln_$tag $S/$tag.tsv --format-output query,target,bits,evalue,alntmscore,qtmscore,ttmscore,lddt,prob --threads 16 >> $W/${tag}_$rep.log 2>&1
  /home/noahh/frontier_testbed/env/bin/python - "$S/$tag.tsv" "$rec" "$tag" "$rep" "$t0" "$t1" "$*" <<'P'
import sys, json, re
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin"); import zeval
tsv, rec, tag, rep, t0, t1, args = sys.argv[1:]
# strip .pdb suffix from names
lines = [l.split("\t") for l in open(tsv)]
hits = {}
for p in lines:
    q, t = p[0].replace(".pdb", ""), p[1].replace(".pdb", "")
    hits.setdefault(q, []).append((t, float(p[2])))
out = {"tag": tag, "rep": int(rep), "tool": "foldseek d609cff", "args": args, "wall_s": float(t1) - float(t0), "threads": 16, "n_hits": len(lines)}
for qs in ("all", "test", "dev"):
    E = zeval.scope_evaluator(qs); r = E.eval_hits(hits); out[qs] = {"summary": r["summary"], **{k: r[k] for k in r if k.startswith("sens")}}
json.dump(out, open(rec, "w"), indent=1); print(tag, rep, out["wall_s"], zeval.fmt(r))
P
}
for rep in 1 2; do
  run fs_default_aa $rep
  run fs_default_3di $rep --alignment-type 0
  run fs_exh_aa $rep --exhaustive-search 1 -e inf
  run fs_exh_3di $rep --exhaustive-search 1 -e inf --alignment-type 0
  run fs_einf_aa $rep -e inf
done
