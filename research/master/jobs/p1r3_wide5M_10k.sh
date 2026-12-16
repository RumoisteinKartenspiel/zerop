# TIMEOUT: 14400
# 3D on the top 10k at 5 M (does the 0.5 M trend 5k -> 10k hold at scale?): GPU-prefilter union WCCN 10k + prefilter 10k. Otherwise as p1r3_wide5M: stage-2 SW tables
# reused (p1u5 / p1w5); only the entries in each query's top 5,000 by SW/sqrt(min L) are expanded on disk for the 3D stage.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
late() { [ $(date -u +%H%M) -ge 0535 ] && [ $(date -u +%H%M) -lt 0700 ]; }   # borrowed lanes end 06:00 UTC
for x in dump50k.u20_wccn10k_gp10k:20000:p1u5; do m=$(echo $x | cut -d: -f1); k=$(echo $x | cut -d: -f2); md=/dev/shm/zerop_master/$(echo $x | cut -d: -f3)
  sw=$md/$m@5000000_K${k}_afdb.swall.tsv; [ -s $sw ] || { echo "missing $sw"; exit 1; }
  [ -s middle2_test_${m#dump50k.}_5M_K${k}_r3d10000.json ] && continue
  X=$W/scratch/r3w10_$(echo $m | tr -c "a-zA-Z0-9\n" _); mkdir -p $X
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 80 ] && [ ! -s $X/afdb.meta ]; do sleep 60; done
  [ -s $X/ids.txt ] || $P - "$sw" "$X/ids.txt" <<'PY' || exit 1
import sys, numpy as np
sw, out = sys.argv[1], sys.argv[2]; D = "/home/noahh/frontier_testbed/data/afdb50_sample"
H = {}; need = set()
for l in open(sw):
    p = l.split("\t"); H.setdefault(p[0], []).append((float(p[2]), p[1]))
n2k = {}; Lt = {}
for l in open(D + "/fsdb/afdb50.lookup"): k, n, _ = l.split("\t"); n2k[n] = int(k)
allt = set(t for v in H.values() for _, t in v)
for l in open(D + "/fsdb/afdb50_ss.index"):
    k, o, s_ = l.split()
    Lt[int(k)] = int(s_) - 2
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import vecs as V
names = V.scope_names(); Lq = {n: len(s) for n, s in zip(names, V.scope_3di(names))}
for q, v in H.items():
    sc = sorted(((s / np.sqrt(min(Lq[q], Lt[n2k[t]])), t) for s, t in v), reverse=True)[:10000]
    need |= {n2k[t] for _, t in sc}
keys = np.load(D + "/vec/afdb.z3i8.keys.npy"); rows = np.searchsorted(keys, np.array(sorted(need)))
np.savetxt(out + ".tmp", rows, fmt="%d"); import os; os.replace(out + ".tmp", out); print(len(rows))
PY
  while [ ! -s $X/afdb.meta ] && pgrep -u $(id -u) -f "zerop_compact_v1 expand" > /dev/null; do sleep 30; done   # one expansion at a time
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
  late && { echo "too late for the borrowed lane"; exit 0; }
  for n in 10000; do o=middle2_test_${m#dump50k.}_5M_K${k}_r3d$n.json
    [ -s $o ] || MIDDLE_DIR=$md MID_R3D_N=$n $P middle2.py "$m@5000000" $k $X/afdb $QDB $o || exit 1
  done
  rm -rf $X $md/$m@5000000_*.cands
done
exit 0
