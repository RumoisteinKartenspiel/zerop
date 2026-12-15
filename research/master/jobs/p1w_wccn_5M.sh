# TIMEOUT: 10800
# coordinator item (b) at 5 M: DEV-fitted WCCN (+CSLS) -> top 10k -> SW/sqrt(min L) -> top 1000 -> 3D, 300 TEST queries.
# Candidate entries expanded on disk (work directory), removed afterwards.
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
m=sum0.5-wccn0.1+csls
[ -s "contam/dump50k.$m@5000000.npz" ] || $P scale_recall.py contam/dump50k_runs_wccn5M.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes 5000000 --methods $m --dump-top contam/dump50k --dump-n 300 || exit 1
mid_big $m 5000000 5M /dev/shm/zerop_master/p1w5 || exit 1
