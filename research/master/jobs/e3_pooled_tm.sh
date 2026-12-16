# TIMEOUT: 43200
# E3 (review 2026-12-16): independent TM-align truth on the pooled top-1000 of all compared lists (M1 / M2 / M2+WCCN middle,
# unions, Foldseek-GPU default / ms10k / -e inf / rerank, Foldseek exhaustive -e inf) at 0.5 M (A, B), 5 M, 7.5 M;
# P@100/300/1000 by TM(shorter) and TM(query), paired fold-cluster bootstrap. 16 threads, nice. Rerunnable (pair cache):
# queued twice, the second copy at the end of zerop_cpu collects the lists of E1 / E2 / E4 once they exist.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; O=$W/e_review/e3; mkdir -p $O
$P e_tm.py pooled $O/pooled_tm.json 16 > $O/pooled_tm_$(date -u +%H%M).log 2>&1 || exit 1
cp $O/pooled_tm.json $O/pooled_tm_$(date -u +%m%d_%H%M).json; exit 0
