# TIMEOUT: 7200
# Hold-out B, label-free: the fully held-out configuration (wtm vectors fitted on AFDB TM pairs only, no SCOPe label; union
# and 3D budgets chosen on set A) on the 300 set-B queries: wtm default K1000, wtm middle 10k (3D 5k), union wtm 10k + GPU
# prefilter 10k (3D 1k / 3k / 5k). Same truth and Foldseek lists as p1_holdB.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; MD=/dev/shm/zerop_master/p1hb; ADB=/dev/shm/zerop_master/p8s_500000/afdb; QB=$MD/qB
bash $W/jobs/p8s_build.sh || exit 1
V=dump50kB.sum0.5-wtm0.1+csls@500000
[ -s contam/$V.npz ] || $P scale_recall.py contam/dump50kB_runs_wtm.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes 500000 --methods sum0.5-wtm0.1+csls --dump-top contam/dump50kB --dump-n 300 --dump-seed 5 --dump-exclude contam/dump.t0@500000.npz > holdB/scale_recall_wtm.log 2>&1 || exit 1
$P -c "import numpy as np; a=np.load('contam/$V.npz')['qsel']; b=np.load('contam/dump50kB.sum0.5-wccn0.1+csls@500000.npz')['qsel']; assert (a==b).all(); print('same B queries')" || exit 1
U=dump50kB.u20_wtm10k_gp10k@500000
[ -s contam/$U.npz ] || UNION_REF=$V $P make_union_dump.py $U 20000 $V vec:$V:10000 tsv:$MD/gp.tsv:10000 > /dev/null || exit 1
export MIDDLE_DIR=$MD
[ -s holdB/middle2_B_wtm_K1000.json ] || MID_VARIANTS=vec $P middle2.py $V 1000 $ADB $QB holdB/middle2_B_wtm_K1000.json > /dev/null || exit 1
[ -s holdB/middle2_B_wtm_K10000_r3d5000.json ] || MID_VARIANTS=swn MID_R3D_N=5000 $P middle2.py $V 10000 $ADB $QB holdB/middle2_B_wtm_K10000_r3d5000.json > /dev/null || exit 1
for n in 1000 3000 5000; do
  [ -s holdB/middle2_B_u20wtm_r3d$n.json ] || MID_VARIANTS=swn MID_R3D_N=$n $P middle2.py $U 20000 $ADB $QB holdB/middle2_B_u20wtm_r3d$n.json > /dev/null || exit 1
done
$P holdB_eval.py holdB/dense_B.tm04.tsv $MD $MD/fs holdB/holdB_eval.json > holdB/holdB_eval.txt 2>&1 || exit 1
exit 0
