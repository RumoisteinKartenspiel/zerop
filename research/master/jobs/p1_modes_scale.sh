# TIMEOUT: 10800
# Tool modes at scale for the two-truths curve: the plain pipeline (no middle stage) with WCCN vector top K1 = 500 (fast),
# 1000 (default), 2000 (sensitive) -> SW -> 3D -> top 1000, at 0.5 M and 5 M (middle2 with K1 = 500/1000/2000; variants vec
# and sw; 'sw' at K1 2000 approximates the engine's sensitive mode). 5 M candidates (<= 2000 per query) expanded on disk.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
bash $W/jobs/p8s_build.sh || exit 1
for k in 500 1000 2000; do V=dump50k.sum0.5-wccn0.1+csls
  [ -s middle2_test_modes_wccn_K$k.json ] || MIDDLE_DIR=/dev/shm/zerop_master/p1f2 $P middle2.py "$V@500000" $k /dev/shm/zerop_master/p8s_500000/afdb $QDB middle2_test_modes_wccn_K$k.json || exit 1
done
X=$W/scratch/modes5M; mkdir -p $X
[ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/dump50k.sum0.5-wccn0.1+csls@5000000.npz')['top'][:, :2000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || exit 1
[ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
for k in 500 1000 2000; do
  [ -s middle2_test_modes_wccn_5M_K$k.json ] || MIDDLE_DIR=/dev/shm/zerop_master/p1m5w $P middle2.py "dump50k.sum0.5-wccn0.1+csls@5000000" $k $X/afdb $QDB middle2_test_modes_wccn_5M_K$k.json || exit 1
done
rm -rf $X /dev/shm/zerop_master/p1m5w/*.cands
exit 0
