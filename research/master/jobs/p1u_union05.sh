# TIMEOUT: 14400
# coordinator 22:40 item (3): candidate generation from a union of sources, then our middle stage (SW over the union ->
# top 1000 by SW/sqrt(min L) -> 3D), 300 TEST queries at 0.5 M; lists go to p1f2 so the structure truth sees them.
# U_fs10k: Foldseek -s 9.5 --max-seqs 10000 hits alone (their candidates, our scoring; ~1,900 per query)
# U_v5k_fs5k: our vector top 5k + Foldseek max-seqs-10k top 5k, filled to 10k from our vector order
# U_v9k_fsdef: our vector + Foldseek default hits (<= 1000), filled to 10k
# U_v5k_ung5k: our vector top 5k + ungapped-diagonal top 1000 (re-ranked from vector top 50k), filled to 10k
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
bash /home/noahh/frontier_testbed/zerop_master/jobs/p8s_build.sh || exit 1
A=/dev/shm/zerop_master/p8s_500000/afdb; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q; F=/dev/shm/zerop_master/fs_fixed; V=dump50k.sum0.5+csls@500000
[ -s $F/fs_s9.5ms10k_500000.tsv ] || $P ../phase8/fs_fix_names.py /dev/shm/zerop_master/fs_scale/fs_s9.5ms10k_500000.tsv $F/fs_s9.5ms10k_500000.tsv /dev/shm/zerop_master/fs_scale/afdb_500000.keys || exit 1
[ -s $F/fs_default_500000.tsv ] || $P ../phase8/fs_fix_names.py /dev/shm/zerop_master/fs_scale/fs_default_500000.tsv $F/fs_default_500000.tsv /dev/shm/zerop_master/fs_scale/afdb_500000.keys || exit 1
mk() { [ -s contam/$1.npz ] || $P make_union_dump.py "$@" || exit 1; }
mk union_fs10k@500000 10000 none tsv:$F/fs_s9.5ms10k_500000.tsv:10000
mk union_v5k_fs5k@500000 10000 $V vec:$V:5000 tsv:$F/fs_s9.5ms10k_500000.tsv:5000
mk union_v9k_fsdef@500000 10000 $V vec:$V:9000 tsv:$F/fs_default_500000.tsv:1000
mk union_v5k_ung1k@500000 10000 $V vec:$V:5000 ung:$PWD/ungapped_sum0.5+csls_K50000_top1000.npz:1000
for u in union_fs10k union_v5k_fs5k union_v9k_fsdef union_v5k_ung1k; do
  [ -s middle2_test_${u}_K10000.json ] || $P middle2.py "$u@500000" 10000 $A $QDB middle2_test_${u}_K10000.json || exit 1
done
