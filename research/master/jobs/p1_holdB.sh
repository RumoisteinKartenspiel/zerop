# TIMEOUT: 14400
# Hold-out B: the union budget (10k + 10k) and the number of entries sent to 3D (3k / 5k) were chosen on the 300 phase-1c
# TEST queries (set A). Repeat the key comparison on 300 further TEST queries disjoint from A (set B, scale_recall.py
# --dump-seed 5 --dump-exclude A), 0.5 M + SCOPe, nothing re-chosen: structure truth from exhaustive 0p runs of B (dense
# 0.5 M, top 50,000 by score 3D-rescored; SCOPe all-vs-all), our pipelines (default K1000, WCCN middle 10k, GPU-prefilter
# union 20k; 3D on 1k / 3k / 5k), Foldseek default / max-seqs 10k / exhaustive (8 threads, not timed), Foldseek-GPU default.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; H=$W/phase1/holdB; MD=/dev/shm/zerop_master/p1hb; FD=$MD/fs; mkdir -p $H $MD $FD
FS=/home/noahh/programs/foldseek/bin/foldseek; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; X=$W/scratch/fsg_500000; QF=/dev/shm/zerop_master/fs_scope/db
T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; ADB=/dev/shm/zerop_master/p8s_500000/afdb
nvidia-smi --query-gpu=index,name,uuid --format=csv > $H/gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $H/gpu.csv
bash $W/jobs/p8s_build.sh || exit 1
V=dump50kB.sum0.5-wccn0.1+csls@500000
[ -s contam/$V.npz ] || $P scale_recall.py contam/dump50kB_runs.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000,20000,50000 --sizes 500000 --methods sum0.5-wccn0.1+csls --dump-top contam/dump50kB --dump-n 300 --dump-seed 5 --dump-exclude contam/dump.t0@500000.npz > $H/scale_recall.log 2>&1 || exit 1
$P holdB_prep.py $V $MD > $H/prep.log 2>&1 || exit 1; QDB=$MD/qB
# Foldseek query DB of B (every component subset explicitly: createsubdb links headers otherwise)
for e in "" _ss _ca _h; do [ -s $MD/fq$e.dbtype ] || $FS createsubdb $MD/queries.keys $QF$e $MD/fq$e --subdb-mode 1 >> $H/prep.log 2>&1 || exit 1; done
if [ -L $MD/fq_h.index ]; then rm -f $MD/fq_h $MD/fq_h.index $MD/fq_h.dbtype; $FS createsubdb $MD/queries.keys ${QF}_h $MD/fq_h --subdb-mode 1 >> $H/prep.log 2>&1 || exit 1; fi
[ $(wc -l < $MD/fq.index) = 300 ] && [ $(wc -l < $MD/fq_h.index) = 300 ] || { echo "bad query DB"; exit 1; }
# 1. structure truth: exhaustive dense 0p over the 0.5 M AFDB set (TM >= 0.4 rows kept)
if [ ! -s $H/dense_B.tm04.tsv ]; then
  ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=8 $W/bin_fe/zerop_fe_gpu_v5 search $QDB $ADB $MD/dense.tsv --dense --max-out 50000 --no-exclude-self --cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias --rescore3d --tm-fast1 --timing-json $H/dense.timing.json > $H/dense.log 2>&1 || exit 1
  awk -F'\t' '$5 >= 0.4' $MD/dense.tsv > $H/dense_B.tm04.tsv.tmp && mv $H/dense_B.tm04.tsv.tmp $H/dense_B.tm04.tsv && rm -f $MD/dense.tsv
fi
# 2. Foldseek-GPU prefilter (20k) for the union, Foldseek-GPU default list
if [ ! -s $MD/gp.tsv ]; then rm -rf $MD/gp $MD/gp.*
  $FG ungappedprefilter $MD/fq_ss $X/mpad_ss $MD/gp --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 8 > $H/gp.log 2>&1 || exit 1
  $FG createtsv $MD/fq $X/mpad $MD/gp $MD/gp.tsv.tmp --threads 8 >> $H/gp.log 2>&1 && mv $MD/gp.tsv.tmp $MD/gp.tsv || exit 1; rm -rf $MD/gp $MD/gp.[0-9]* $MD/gp.index $MD/gp.dbtype
fi
fsrun() {  # fsrun TAG BIN DB ARGS...
  local t=$1 B=$2 M=$3; shift 3; [ -s $FD/$t.tsv ] && return 0; rm -rf $MD/a_$t* $MD/t_$t
  $B search $MD/fq $M $MD/a_$t $MD/t_$t --threads 8 -a "$@" > $H/$t.log 2>&1 || return 1
  $B convertalis $MD/fq $M $MD/a_$t $FD/$t.tsv.tmp --format-output query,target,bits,alntmscore --threads 8 >> $H/$t.log 2>&1 && mv $FD/$t.tsv.tmp $FD/$t.tsv || return 1
  rm -rf $MD/a_$t* $MD/t_$t; }
fsrun fsgpu_default_B $FG $X/mpad --gpu 1 || exit 1
# 3. our pipelines
UNION_REF=$V $P make_union_dump.py dump50kB.u20_wccn10k_gp10k@500000 20000 $V vec:$V:10000 tsv:$MD/gp.tsv:10000 > $H/union.log 2>&1 || exit 1
export MIDDLE_DIR=$MD
[ -s $H/middle2_B_K1000.json ] || $P middle2.py $V 1000 $ADB $QDB $H/middle2_B_K1000.json > $H/m_K1000.log 2>&1 || exit 1
for n in 1000 3000 5000; do
  [ -s $H/middle2_B_wccn_K10000_r3d$n.json ] || MID_VARIANTS=swn MID_R3D_N=$n $P middle2.py $V 10000 $ADB $QDB $H/middle2_B_wccn_K10000_r3d$n.json > $H/m_w$n.log 2>&1 || exit 1
  [ -s $H/middle2_B_u20gp_K20000_r3d$n.json ] || MID_VARIANTS=swn MID_R3D_N=$n $P middle2.py dump50kB.u20_wccn10k_gp10k@500000 20000 $ADB $QDB $H/middle2_B_u20gp_K20000_r3d$n.json > $H/m_u$n.log 2>&1 || exit 1
done
# 4. Foldseek CPU lists (8 threads, not timed)
fsrun fs_default_B $FS $X/m || exit 1
fsrun fs_ms10k_B $FS $X/m -s 9.5 --max-seqs 10000 -e 10 || exit 1
fsrun fs_exh_B $FS $X/m --exhaustive-search 1 -e 10 || exit 1
$P holdB_eval.py $H/dense_B.tm04.tsv $MD $FD $H/holdB_eval.json > $H/holdB_eval.txt 2>&1 || exit 1
exit 0
