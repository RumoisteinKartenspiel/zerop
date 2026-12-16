# TIMEOUT: 90000
# S2 (owner 2026-12-16, scalability): inverted-file (cluster) search. k-means lists over the M2 vectors (sum0.5+csls);
# a query scans only the members of its nprobe nearest lists. Sweep nlist {1024, 4096, 16384} x nprobe {16, 64, 256} at
# N = 0.5 / 1 / 2 / 5 / 7.5 M: Stage-1 recall, fraction of N scanned, and the real compressed size of a representative +
# member-delta layout (512-bit sign codes XOR the list centroid's code, zstd). Then the middle stage (10k, 3D on 1k / 3k) on
# the IVF candidates at 5 / 7.5 M and structure-truth precision vs flat M2 middle and Foldseek-GPU.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
MS=""; for nl in 1024 4096 16384; do for np_ in 16 64 256; do MS="$MS,ivf${nl}p${np_}:sum0.5+csls"; done; done
for n in 500000 1000000 2000000 5000000 all; do
  S2_DELTA=1 $P scale_recall.py $O/s2_ivf.json --budgets 1000,5000,10000 --sizes $n --methods "${MS#,}" --dump-top contam/dump50k --dump-n 300 > $O/s2_ivf_$n.log 2>&1 || echo "FAILED ivf@$n" >> $O/s2_notes.txt
done
for n in 5000000 all; do for m in "ivf16384p64:sum0.5+csls" "ivf16384p256:sum0.5+csls" "ivf4096p64:sum0.5+csls"; do
  mid_run "$m" $n "1000 3000" || echo "FAILED middle $m@$n" >> $O/s2_notes.txt; done; done
$P e_paired.py $O/s2_paired_5M.json 5M '(ivf|s1_5M.*sum0\.5\+csls)' fsgpu_default_5000000,fsgpu_ms10k_5000000 > $O/s2_paired_5M.txt 2>&1
$P e_paired.py $O/s2_paired_75M.json 75M '(ivf|s1_75M.*sum0\.5\+csls)' fs_gpu_default_all,fs_gpu_ms10k_all > $O/s2_paired_75M.txt 2>&1
$P s_summary.py > /dev/null 2>&1
date -u +%FT%TZ > $O/S2_DONE; exit 0
