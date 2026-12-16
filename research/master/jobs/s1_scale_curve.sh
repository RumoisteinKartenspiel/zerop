# TIMEOUT: 100000
# S1 (owner 2026-12-16, scalability): time / memory / accuracy against database size N = 0.5, 1, 2, 5, 7.5 M (nested
# subsets of the AFDB50 sample + SCOPe40, as phase 1b), 300 TEST queries (set A). M2 flat (sum0.5+csls), M2-WCCN flat, and
# the 64-byte two-level index (ITQ-512 sign codes over all entries -> top 0.4 % -> full WCCN vectors), each with middle 10k
# and 3D on 1k / 3k. Outputs e_review/scale/. Existing identical runs at 0.5 / 5 / 7.5 M are reused (copied), not rerun.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
L2="2lvl:sum0.5-wccn0.1-itq512a+csls>sum0.5-wccn0.1+csls@0.004"
# stage-1 dumps + recall at 1 M / 2 M (and the two-level index at 0.5 M)
for n in 1000000 2000000; do
  ms=""; for m in "sum0.5+csls" "sum0.5-wccn0.1+csls"; do [ -s "contam/dump50k.$m@$n.npz" ] || ms="$ms,$m"; done
  [ -n "$ms" ] && { $P scale_recall.py $O/s1_recall.json --budgets 1000,5000,10000 --sizes $n --methods "${ms#,}" --dump-top contam/dump50k --dump-n 300 > $O/s1_recall_$n.log 2>&1 || exit 1; }
done
for n in 500000 1000000 2000000; do
  [ -s "contam/dump50k.$L2@$n.npz" ] || $P scale_recall.py $O/s1_recall_2lvl.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000 --sizes $n --methods "$L2" --dump-top contam/dump50k --dump-n 300 > $O/s1_recall_2lvl_$n.log 2>&1 || exit 1
done
# reuse existing middle runs (identical settings) at 0.5 / 5 / 7.5 M
cpx() { [ -s "$1" ] && [ ! -s "$2" ] && cp "$1" "$2"; return 0; }
R=$W/phase1; E2=$W/e_review/e2
cpx $R/middle2_test_sum0.5+csls_K10000.json $O/middle2_05M_sum0.5+csls_r3d1000.json
cpx $R/middle2_test_sum0.5+csls_5M_K10000.json $O/middle2_5M_sum0.5+csls_r3d1000.json
cpx $R/middle2_test_sum0.5+csls_75M_K10000.json $O/middle2_75M_sum0.5+csls_r3d1000.json
cpx $E2/middle2_A_sum0.5+csls_K10000_r3d3000.json $O/middle2_05M_sum0.5+csls_r3d3000.json
cpx $E2/middle2_5M_sum0.5+csls_K10000_r3d3000.json $O/middle2_5M_sum0.5+csls_r3d3000.json
cpx $E2/middle2_75M_sum0.5+csls_K10000_r3d3000.json $O/middle2_75M_sum0.5+csls_r3d3000.json
cpx $R/middle2_test_sum0.5-wccn0.1+csls_K10000.json $O/middle2_05M_sum0.5-wccn0.1+csls_r3d1000.json
cpx $R/middle2_test_sum0.5-wccn0.1+csls_K10000_r3d3000.json $O/middle2_05M_sum0.5-wccn0.1+csls_r3d3000.json
cpx $R/middle2_test_sum0.5-wccn0.1+csls_5M_K10000.json $O/middle2_5M_sum0.5-wccn0.1+csls_r3d1000.json
cpx $R/middle2_test_sum0.5-wccn0.1+csls_5M_K10000_r3d3000.json $O/middle2_5M_sum0.5-wccn0.1+csls_r3d3000.json
cpx $R/middle2_test_sum0.5-wccn0.1+csls_75M_K10000.json $O/middle2_75M_sum0.5-wccn0.1+csls_r3d1000.json
cpx $R/middle2_test_sum0.5-wccn0.1+csls_75M_K10000_r3d3000.json $O/middle2_75M_sum0.5-wccn0.1+csls_r3d3000.json
cpx "$R/middle2_test_${L2}_5M_K10000.json" "$O/middle2_5M_$(safe "$L2")_r3d1000.json"
cpx "$R/middle2_test_${L2}_75M_K10000.json" "$O/middle2_75M_$(safe "$L2")_r3d1000.json"
# new runs: 1 M and 2 M for all three, the two-level index at 0.5 M, and 3D on 3k for the two-level index at 5 / 7.5 M
for n in 1000000 2000000; do for m in "sum0.5+csls" "sum0.5-wccn0.1+csls" "$L2"; do mid_run "$m" $n "1000 3000" || echo "FAILED $m@$n" >> $O/s1_notes.txt; done; done
mid_run "$L2" 500000 "1000 3000" || echo "FAILED $L2@500000" >> $O/s1_notes.txt
for n in 5000000 all; do mid_run "$L2" $n "3000" || echo "FAILED $L2@$n r3d3000" >> $O/s1_notes.txt; done
# structure-truth precision where truth exists
$P e_paired.py $O/s1_paired_05A.json 05A '(s1_05M|p1f2).*(sum0\.5\+csls|sum0\.5-wccn0\.1\+csls|2lvl)' fsgpu_default_500000,fsgpu_ms10k_500000 > $O/s1_paired_05A.txt 2>&1
$P e_paired.py $O/s1_paired_5M.json 5M '(sum0\.5\+csls|sum0\.5-wccn0\.1\+csls|2lvl)' fsgpu_default_5000000,fsgpu_ms10k_5000000 > $O/s1_paired_5M.txt 2>&1
$P e_paired.py $O/s1_paired_75M.json 75M '(sum0\.5\+csls|sum0\.5-wccn0\.1\+csls|2lvl)' fs_gpu_default_all,fs_gpu_ms10k_all > $O/s1_paired_75M.txt 2>&1
$P s_summary.py > /dev/null 2>&1
date -u +%FT%TZ > $O/S1_DONE; exit 0
