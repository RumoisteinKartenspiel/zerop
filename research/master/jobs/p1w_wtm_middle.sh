# TIMEOUT: 14400
# coordinator item (b) with the label-free metric: AFDB-TM-fitted WCCN (+CSLS) -> vector top 10k -> SW/sqrt(min L) middle
# -> top 1000 -> 3D, 300 TEST queries, at 0.5 M (p8s_500000 DB; lists feed the union truth) and 5 M (candidate union on disk).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
[ -s wccn_tm_l0.1.npz ] || { echo "needs p2_wtm_fit_eval first (same lane)"; exit 1; }
m=sum0.5-wtm0.1+csls
for n in 500000 5000000; do [ -s "contam/dump50k.$m@$n.npz" ] || $P scale_recall.py contam/dump50k_runs_wtm.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes $n --methods $m --dump-top contam/dump50k --dump-n 300 || exit 1; done
bash $W/jobs/p8s_build.sh || exit 1
[ -s middle2_test_${m}_K10000.json ] || $P middle2.py "dump50k.$m@500000" 10000 /dev/shm/zerop_master/p8s_500000/afdb $QDB middle2_test_${m}_K10000.json || exit 1
X=$W/scratch/p1w5_wtm; mkdir -p $X
if [ ! -s middle2_test_${m}_5M_K10000.json ]; then
  [ -s $X/ids.txt ] || $P -c "
import numpy as np
t = np.load('contam/dump50k.$m@5000000.npz')['top'][:, :10000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
  MIDDLE_DIR=/dev/shm/zerop_master/p1w5 $P middle2.py "dump50k.$m@5000000" 10000 $X/afdb $QDB middle2_test_${m}_5M_K10000.json || exit 1
fi
rm -rf $X /dev/shm/zerop_master/p1w5/*wtm*.cands
