# TIMEOUT: 21600
# coordinator item (b) at 7.5 M (all sampled AFDB): middle stage (top 10k -> SW/sqrt(min L) -> top 1000 -> 3D) for ours
# (sum+CSLS), DEV-fitted WCCN and 0p t0; vector top-1000 ("vec") variant gives each method's plain pipeline. 300 TEST queries.
# One method's candidates at a time on disk (~20 KB / entry), removed afterwards.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
mid_big() {  # mid_big METHOD SIZE SUFFIX MIDDLE_DIR
  local m=$1 n=$2 sfx=$3 md=$4; local o=middle2_test_${m}_${sfx}_K10000.json; [ -s $o ] && return 0
  local X=$W/scratch/mb_${sfx}_$(echo $m | tr -c "a-zA-Z0-9\n" _); mkdir -p $X
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load(\"contam/dump50k.$m@$n.npz\")[\"top\"][:, :10000]; u = np.unique(t[t >= 0]); np.savetxt(\"$X/ids.txt.tmp\", u, fmt=\"%d\"); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || return 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || return 1
  MIDDLE_DIR=$md $P middle2.py "dump50k.$m@$n" 10000 $X/afdb $QDB $o || return 1
  rm -rf $X; rm -f $md/dump50k.$m@${n}_*.cands
}
for m in sum0.5-wccn0.1+csls sum0.5+csls t0; do
  [ -s "contam/dump50k.$m@all.npz" ] || $P scale_recall.py contam/dump50k_runs_all2.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes all --methods $m --dump-top contam/dump50k --dump-n 300 || exit 1
  mid_big $m all 75M /dev/shm/zerop_master/p1w75 || exit 1
done
