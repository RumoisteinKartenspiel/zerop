# TIMEOUT: 3600
# Hold-out B, CPU k-mer prefilter union: Foldseek k-mer prefilter (search's parameters, max-seqs 20000, 16 threads) for the
# set-B queries, union WCCN 10k + k-mer 10k, middle stage, 3D on 3k / 5k (choices from set A), 0.5 M.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; H=$W/phase1/holdB; MD=/dev/shm/zerop_master/p1hb; X=$W/scratch/fsg_500000; ADB=/dev/shm/zerop_master/p8s_500000/afdb
FS=/home/noahh/programs/foldseek/bin/foldseek
bash $W/jobs/p8s_build.sh || exit 1
if [ ! -s $MD/km.tsv ]; then rm -rf $MD/kp*
  $FS prefilter $MD/fq_ss $X/m_ss $MD/kp --sub-mat 'aa:3di.out,nucl:3di.out' --seed-sub-mat 'aa:3di.out,nucl:3di.out' -s 9.5 -k 0 --target-search-mode 0 --k-score seq:2147483647,prof:2147483647 --alph-size aa:21,nucl:5 --max-seq-len 65535 --max-seqs 20000 --split 0 --split-mode 2 --split-memory-limit 0 -c 0 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --diag-score 1 --exact-kmer-matching 0 --mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 --min-ungapped-score 30 --add-self-matches 0 --spaced-kmer-mode 1 --db-load-mode 0 --pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 --threads 16 > $H/km.log 2>&1 || exit 1
  $FS createtsv $MD/fq $X/m $MD/kp $MD/km.tsv.tmp --threads 16 >> $H/km.log 2>&1 && mv $MD/km.tsv.tmp $MD/km.tsv || exit 1; rm -rf $MD/kp*
fi
V=dump50kB.sum0.5-wccn0.1+csls@500000; U=dump50kB.u20_wccn10k_km10k@500000
[ -s contam/$U.npz ] || UNION_REF=$V $P make_union_dump.py $U 20000 $V vec:$V:10000 tsv:$MD/km.tsv:10000 > /dev/null || exit 1
for n in 3000 5000; do o=holdB/middle2_B_u20km_r3d$n.json
  [ -s $o ] || MIDDLE_DIR=$MD MID_R3D_N=$n $P middle2.py $U 20000 $ADB $MD/qB $o > /dev/null || exit 1
done
$P holdB_eval.py $H/dense_B.tm04.tsv $MD $MD/fs $H/holdB_eval.json > $H/holdB_eval.txt 2>&1 || exit 1
$P holdB_rows.py || exit 1
exit 0
