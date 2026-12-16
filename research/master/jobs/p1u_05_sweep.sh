# TIMEOUT: 14400
# Candidate-budget sweep at 0.5 M for the middle stage (300 TEST queries, p8s_500000 DB, our middle2): WCCN vector alone
# and WCCN vector + Foldseek 3Di k-mer prefilter (kmer20k_500000.tsv from p1u_big; built here if missing), budgets 5k / 20k /
# 50k (10k and 20k unions exist from p1u_union05 / p1u_big), and all three sources (WCCN vector + Foldseek-GPU max-seqs-10k
# hits + k-mer) at 20k. middle2 records SW / 3D stage times per run, so ms/query per budget comes with it.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q; F=/dev/shm/zerop_master/fs_fixed; K=$F/kmer20k_500000.tsv; G=$F/fsgpu_ms10k_500000.tsv
[ -s $K ] || { echo "missing $K (p1u_big builds it)"; exit 1; }
bash $W/jobs/p8s_build.sh || exit 1
mk() { [ -s contam/$1.npz ] || $P make_union_dump.py "$@" || return 1; }
mid05() { [ -s middle2_test_$1_K$2.json ] || $P middle2.py "$1@500000" $2 /dev/shm/zerop_master/p8s_500000/afdb $QDB middle2_test_$1_K$2.json || return 1; }
V=dump50k.sum0.5-wccn0.1+csls@500000
mk u05_wccn2500_km2500@500000 5000 $V vec:$V:2500 tsv:$K:2500 || exit 1; mid05 u05_wccn2500_km2500 5000 || exit 1
mk u05_wccn5k@500000 5000 $V vec:$V:5000 || exit 1; mid05 u05_wccn5k 5000 || exit 1
mk u20_wccn7k_fsg7k_km7k@500000 20000 $V vec:$V:7000 tsv:$G:7000 tsv:$K:7000 || exit 1; mid05 u20_wccn7k_fsg7k_km7k 20000 || exit 1
mk u50_wccn30k_km20k@500000 50000 $V vec:$V:30000 tsv:$K:20000 || exit 1; mid05 u50_wccn30k_km20k 50000 || exit 1
mk u50_wccn50k@500000 50000 $V vec:$V:50000 || exit 1; mid05 u50_wccn50k 50000 || exit 1
exit 0
