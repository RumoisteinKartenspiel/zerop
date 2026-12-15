# TIMEOUT: 14400
# coordinator 22:40 item (3) at 5 M: union candidate sources + our middle stage (SW over 10k -> top 1000 by SW/sqrt(min L)
# -> 3D), 300 TEST queries. Sources: Foldseek-GPU --max-seqs 10000 list (p8_fsgpu, same lane, correct names), Foldseek
# CPU default list (names fixed), our vector order. Candidate entries expanded on disk per run, removed afterwards.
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
G=/home/noahh/frontier_testbed/zerop_master/scratch/fsg_5000000/fsgpu_ms10k_5000000.tsv; F=/dev/shm/zerop_master/fs_fixed; V=dump50k.sum0.5+csls@5000000
[ -s $G ] || { echo "needs p8_fsgpu first (same lane)"; exit 1; }
[ -s $F/fs_default_5000000.tsv ] || $P ../phase8/fs_fix_names.py /dev/shm/zerop_master/fs_scale/fs_default_5000000.tsv $F/fs_default_5000000.tsv /dev/shm/zerop_master/fs_scale/afdb_5000000.keys || exit 1
mk() { [ -s contam/$1.npz ] || $P make_union_dump.py "$@" || exit 1; }
mk dump50k.union_fsg10k@5000000 10000 none tsv:$G:10000
mk dump50k.union_v5k_fsg5k@5000000 10000 $V vec:$V:5000 tsv:$G:5000
mk dump50k.union_v9k_fsdef@5000000 10000 $V vec:$V:9000 tsv:$F/fs_default_5000000.tsv:1000
for u in union_fsg10k union_v5k_fsg5k union_v9k_fsdef; do mid_big $u 5000000 5M /dev/shm/zerop_master/p1u5 || exit 1; done
G5=/dev/shm/zerop_master/fs_fixed/fsgpu_ms10k_500000.tsv; V5=dump50k.sum0.5+csls@500000; bash $W/jobs/p8s_build.sh || exit 1
mk union_fsg10k@500000 10000 none tsv:$G5:10000
mk union_v5k_fsg5k@500000 10000 $V5 vec:$V5:5000 tsv:$G5:5000
for u in union_fsg10k union_v5k_fsg5k; do [ -s middle2_test_${u}_K10000.json ] || $P middle2.py "$u@500000" 10000 /dev/shm/zerop_master/p8s_500000/afdb $QDB middle2_test_${u}_K10000.json || exit 1; done
