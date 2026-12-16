# TIMEOUT: 3600
# Does 3D beyond the top 5k still pay? GPU-prefilter union 20k with 3D on the top 10k (half the candidates), set A (choice)
# and hold-out B (report), 0.5 M; compare with 3D on 3k / 5k.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn MID_R3D_N=10000
W=/home/noahh/frontier_testbed/zerop_master; ADB=/dev/shm/zerop_master/p8s_500000/afdb; MD=/dev/shm/zerop_master/p1hb
bash $W/jobs/p8s_build.sh || exit 1
[ -s middle2_test_u20_wccn10k_gp10k_K20000_r3d10000.json ] || $P middle2.py u20_wccn10k_gp10k@500000 20000 $ADB /dev/shm/zerop_master/p1c/dump.t0@500000_q middle2_test_u20_wccn10k_gp10k_K20000_r3d10000.json > /dev/null || exit 1
[ -s holdB/middle2_B_u20gp_K20000_r3d10000.json ] || MIDDLE_DIR=$MD $P middle2.py dump50kB.u20_wccn10k_gp10k@500000 20000 $ADB $MD/qB holdB/middle2_B_u20gp_K20000_r3d10000.json > /dev/null || exit 1
$P holdB_eval.py holdB/dense_B.tm04.tsv $MD $MD/fs holdB/holdB_eval.json > holdB/holdB_eval.txt 2>&1 || exit 1
$P truth_eval.py truth/two_truths.json > truth/two_truths.log 2>&1 || exit 1
exit 0
