#!/bin/bash
# TIMEOUT: 60000
# NOSTEAL
# E34 (2026-12-28, STATUS "Planned" 2): 3Di scan with 5 bits per residue in GPU memory (libmarv in scratch/scan5/src, patch in phase3/scan5/libmarv_5bit.patch) against the unmodified library built the same way (src0).
# 7.5 M database, 300 set-A queries, lists of 10,000. (1) lists of both builds, and of the unmodified build twice (control for its own order of ties); (2) GPU memory and time through the GPU server, 3 repeats
# without a foreign GPU process, alternating the two builds. FoldMason's version of the scan has no --mask-n-repeat, so both builds run without it. Load is recorded with every time.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh; O=${E34_OUT:-$W/e_review/nm/e34}; G=$W/scratch/e34; mkdir -p $O $G; export CUDA_VISIBLE_DEVICES=6 TMPDIR=$G; unset OMP_NUM_THREADS; rm -f $O/notes.txt
S=/dev/shm/zerop_master/fs_scale; D=${E34_DB:-$W/scratch/nm_e5/mpad_all_ss}; A="--sub-mat aa:3di.out,nucl:3di.out -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --max-seqs 10000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 -v 3"
bin() { echo $W/scratch/scan5/$1/build/src/foldmason; }
gpu_wait_free 6 1440 >> $O/gpu.log || exit 1
for r in "src0 a" "src0 b" "src c"; do set -- $r; rm -f $G/$2.*; nice -n 19 $(bin $1) ungappedprefilter $S/q_ss $D $G/$2 $A --gpu-server 0 > $O/list_$2.log 2>&1 || { echo "$1 $2 failed" >> $O/notes.txt; exit 1; }; done
$P - $G $O <<'E' || echo "comparison failed" >> $O/notes.txt
import sys, glob, json, numpy as np; G, O = sys.argv[1:]
def rd(n):
    ps = [G + "/" + n] if glob.glob(G + "/" + n) else sorted(glob.glob(G + "/" + n + ".[0-9]*"), key=lambda p: int(p.rsplit(".", 1)[1])); b = b"".join(open(p, "rb").read() for p in ps); r = {}
    for l in open(G + "/" + n + ".index"): k, o, m = map(int, l.split()); r[k] = [tuple(x.split(b"\t")[:3]) for x in b[o:o + m - 1].split(b"\n") if x]
    return r
a, b, c = rd("a"), rd("b"), rd("c"); res = {"queries": len(a), "rows": sum(map(len, a.values()))}
for n, y in (("unmodified twice", b), ("5 bits", c)): res[n] = {"queries_identical": sum(a[k] == y.get(k) for k in a), "queries_same_set_and_scores": sum(sorted(a[k]) == sorted(y.get(k, [])) for k in a), "queries_same_score_list": sum([x[1] for x in a[k]] == [x[1] for x in y.get(k, [])] for k in a)}
json.dump(res, open(O + "/identity.json", "w"), indent=1); print(json.dumps(res))
E
for t in 1 2 3; do for v in src0 src; do [ -s $O/time_${v}_$t.json ] && continue
  $(bin $v) gpuserver $D --max-seqs 10000 --db-load-mode 0 > $O/server_$v.log 2>&1 & SRV=$!; sleep ${E34_WAIT:-60}; kill -0 $SRV 2>/dev/null || { echo "server $v failed" >> $O/notes.txt; continue; }
  echo "$v $t $(nvidia-smi -i 6 --query-gpu=memory.used --format=csv,noheader,nounits) MiB load $(cut -d' ' -f1 /proc/loadavg)" >> $O/memory.txt
  $P $W/jobs/quiet_run.py 6 3 $O/time_${v}_$t.json 300 -- bash -c "rm -f $G/t.*; exec nice -n 19 $(bin $v) ungappedprefilter $S/q_ss $D $G/t $A --gpu-server 1" > $O/log_${v}_$t.txt 2>&1 || echo "timing $v $t incomplete" >> $O/notes.txt
  kill $SRV; wait $SRV 2>/dev/null; done; done
rm -f $G/[abct] $G/[abct].*; cat $O/memory.txt; [ -s $O/notes.txt ] && exit 1; date -u +%FT%TZ > $O/E34_DONE
