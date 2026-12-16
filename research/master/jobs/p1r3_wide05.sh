# TIMEOUT: 10800
# Depth gap, scoring side (phase1/depth_gap2/3: ~64 % of the truth neighbours that Foldseek exhaustive finds and the union
# pipeline misses ARE among its 20k candidates; they rank 1,000-5,000 by SW/sqrt(min L), median 2,556). Test: 3D-rescore the
# top 2k / 3k / 5k by SW/sqrt(min L) instead of 1k, final list = top 1000 by final score. 0.5 M, 300 TEST queries; stage-2
# SW tables are reused from the earlier runs (same MIDDLE_DIR), only the 3D stage is new.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
bash $W/jobs/p8s_build.sh || exit 1
for n in 3000 2000 5000; do for x in u20_wccn10k_km10k@500000:20000 dump50k.sum0.5-wccn0.1+csls@500000:10000 u20_wccn10k_gp10k@500000:20000 union_v5k_fsg5k@500000:10000; do
  t=${x%%:*}; k=${x#*:}; o=middle2_test_$(echo ${t%@500000} | sed 's/^dump50k\.//')_K${k}_r3d$n.json
  [ -s $o ] || MID_R3D_N=$n $P middle2.py "$t" $k /dev/shm/zerop_master/p8s_500000/afdb $QDB $o || exit 1
done; done
exit 0
