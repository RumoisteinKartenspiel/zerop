# TIMEOUT: 14400
# Label-free headline pipeline at 7.5 M: wtm vectors (no SCOPe label) 10k + Foldseek k-mer prefilter 10k, middle stage,
# 3D on the top 5k (budgets chosen on set A at 0.5 M). Candidates expanded on disk (one expansion at a time).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
K=/dev/shm/zerop_master/fs_fixed/kmer20k_all.tsv; [ -s $K ] || { echo "missing $K"; exit 1; }
V=dump50k.sum0.5-wtm0.1+csls@all; U=dump50k.u20_wtm10k_km10k
[ -s contam/$V.npz ] || $P scale_recall.py contam/dump50k_runs_wtm75.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes all --methods sum0.5-wtm0.1+csls --dump-top contam/dump50k --dump-n 300 > wtm75_scale_recall.log 2>&1 || exit 1
[ -s contam/$U@all.npz ] || $P make_union_dump.py $U@all 20000 $V vec:$V:10000 tsv:$K:10000 > /dev/null || exit 1
o=middle2_test_u20_wtm10k_km10k_75M_K20000_r3d5000.json
if [ ! -s $o ]; then
  X=$W/scratch/wtm75; mkdir -p $X
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 75 ] && [ ! -s $X/afdb.meta ]; do sleep 60; done
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/$U@all.npz')['top'][:, :20000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || exit 1
  while [ ! -s $X/afdb.meta ] && pgrep -u $(id -u) -f "zerop_compact_v1 expand" > /dev/null; do sleep 30; done   # one expansion at a time (RAM)
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
  MIDDLE_DIR=/dev/shm/zerop_master/p1u5 MID_VARIANTS=swn MID_R3D_N=5000 $P middle2.py "$U@all" 20000 $X/afdb $QDB $o || exit 1
  rm -rf $X; rm -f /dev/shm/zerop_master/p1u5/$U@all_*.cands
fi
exit 0
