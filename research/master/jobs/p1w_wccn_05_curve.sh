# TIMEOUT: 14400
# coordinator item (b) at 0.5 M: DEV-fitted WCCN (+CSLS) -> top 10k -> SW/sqrt(min L) middle -> top 1000 -> 3D (TEST);
# then recall-vs-time curve points: middle with K1 = 2000 / 5000 / 20000 for ours (sum+CSLS), WCCN and 0p t0.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
bash $W/jobs/p8s_build.sh || exit 1; A=/dev/shm/zerop_master/p8s_500000/afdb
m=sum0.5-wccn0.1+csls
[ -s "contam/dump50k.$m@500000.npz" ] || $P scale_recall.py contam/dump50k_runs_wccn05.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes 500000 --methods $m --dump-top contam/dump50k --dump-n 300 || exit 1
[ -s middle2_test_${m}_K10000.json ] || $P middle2.py "dump50k.$m@500000" 10000 $A $QDB middle2_test_${m}_K10000.json || exit 1
for K in 2000 5000 20000; do for mm in $m sum0.5+csls t0; do
  [ -s middle2_test_${mm}_K$K.json ] || MIDDLE_DIR=/dev/shm/zerop_master/p1f5 $P middle2.py "dump50k.$mm@500000" $K $A $QDB middle2_test_${mm}_K$K.json || exit 1
done; done
rm -f /dev/shm/zerop_master/p1f5/*.cands
