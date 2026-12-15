# TIMEOUT: 10800
# phase 8 per-stage timing at 5 M on GPU 6 alone: ours (sum+CSLS) vector top 10k at the nested 5 M subset -> SW over 10k ->
# top 1000 -> 3D ("swn" = middle stage) and the plain K1000 list ("vec": SW + 3D on the vector top 1000). Candidate
# entries (union over the 300 queries) expanded on disk, removed afterwards. Scan time: phase 3 (s1_scan_timing / 54M).
W=/home/noahh/frontier_testbed/zerop_master; P=/home/noahh/frontier_testbed/env/bin/python; O=$W/phase8/mid5M_gpu6; mkdir -p $O
D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; export TMPDIR=/dev/shm/zerop_master/tmp CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
[ -s $O/middle2_test_sum0.5+csls_5M_K10000_gpu6.json ] && exit 0
while [ $(du -s --block-size=1G $W | cut -f1) -gt 95 ]; do sleep 120; done   # work-directory limit 130 GB
X=$W/scratch/p8m5; mkdir -p $X; cd $W/phase1
[ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/dump50k.sum0.5+csls@5000000.npz')['top'][:, :10000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || exit 1
[ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
MIDDLE_DIR=/dev/shm/zerop_master/p8m5 $P middle2.py "dump50k.sum0.5+csls@5000000" 10000 $X/afdb /dev/shm/zerop_master/p1c/dump.t0@500000_q $O/middle2_test_sum0.5+csls_5M_K10000_gpu6.json.tmp || exit 1
mv $O/middle2_test_sum0.5+csls_5M_K10000_gpu6.json.tmp $O/middle2_test_sum0.5+csls_5M_K10000_gpu6.json
cp /dev/shm/zerop_master/p8m5/*timing.json $O/; rm -rf $X /dev/shm/zerop_master/p8m5
