# TIMEOUT: 10800
# H9 / H5 / H2 tests T3, T5, T4 (owner 2026-12-17: 1 B hypotheses). First runs happened directly on 2026-12-17; this job
# only reruns a test whose result JSON is missing (e.g. after a failure), so the queue keeps the results reproducible.
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
O=$W/e_review/h1b; mkdir -p $O; cd $W/phase1
[ -s $O/t3_scale_stats.json ] || $P h1b_scale_stats.py $O/t3_scale_stats.json > $O/t3_scale_stats.log 2>&1 || echo "t3 failed" >> $O/notes.txt
[ -s $O/t5_graph.json ] || $P h1b_graph.py $O/t5_graph.json > $O/t5_graph.log 2>&1 || echo "t5 failed" >> $O/notes.txt
[ -s $O/t4_refcode.json ] || $P h1b_refcode.py $O/t4_refcode.json > $O/t4_refcode.log 2>&1 || echo "t4 failed" >> $O/notes.txt
$P $W/phase1/h1b_summary.py > $O/h1b_summary.log 2>&1
date -u +%FT%TZ > $O/T345_DONE; exit 0
