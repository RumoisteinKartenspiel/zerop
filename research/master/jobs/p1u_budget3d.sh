# TIMEOUT: 10800
# Smaller unions with wide 3D (speed): the union's SW stage is the largest engine cost at scale (140 ms/query at 7.5 M for
# 20k candidates). Budgets 10k (WCCN 5k + GPU prefilter 5k), 15k (5k + 10k, 10k + 5k), 3D on the top 3k / 5k, 0.5 M.
# Chosen on set A (phase-1c TEST queries), reported on hold-out set B (p1_holdB) with nothing re-chosen.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; ADB=/dev/shm/zerop_master/p8s_500000/afdb
bash $W/jobs/p8s_build.sh || exit 1
VA=dump50k.sum0.5-wccn0.1+csls@500000; GA=/dev/shm/zerop_master/fs_fixed/gpref20k_500000.tsv; QA=/dev/shm/zerop_master/p1c/dump.t0@500000_q
VB=dump50kB.sum0.5-wccn0.1+csls@500000; GB=/dev/shm/zerop_master/p1hb/gp.tsv; QB=/dev/shm/zerop_master/p1hb/qB
for u in 5:5 5:10 10:5; do a=${u%:*}; b=${u#*:}; K=$(( (a + b) * 1000 ))
  tA=u$((a+b))_wccn${a}k_gp${b}k@500000; tB=dump50kB.u$((a+b))_wccn${a}k_gp${b}k@500000
  [ -s contam/$tA.npz ] || $P make_union_dump.py $tA $K $VA vec:$VA:$((a*1000)) tsv:$GA:$((b*1000)) > /dev/null || exit 1
  [ -s contam/$tB.npz ] || UNION_REF=$VB $P make_union_dump.py $tB $K $VB vec:$VB:$((a*1000)) tsv:$GB:$((b*1000)) > /dev/null || exit 1
  for n in 5000 3000; do
    o=middle2_test_${tA%@500000}_K${K}_r3d$n.json; [ -s $o ] || MID_R3D_N=$n $P middle2.py $tA $K $ADB $QA $o > /dev/null || exit 1
    o=holdB/middle2_B_${tB#dump50kB.}_r3d$n.json; [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/p1hb MID_R3D_N=$n $P middle2.py $tB $K $ADB $QB $o > /dev/null || exit 1
  done
done
$P holdB_eval.py holdB/dense_B.tm04.tsv /dev/shm/zerop_master/p1hb /dev/shm/zerop_master/p1hb/fs holdB/holdB_eval.json > holdB/holdB_eval.txt 2>&1 || exit 1
$P truth_eval.py truth/two_truths.json > truth/two_truths.log 2>&1 || exit 1
exit 0
