# TIMEOUT: 10800
# End-to-end timed runs of the curve pipelines at 0.5 M on a borrowed A40 (GPU recorded), 2 repeats, 300 TEST queries:
# wall clock of everything after Stage 1 in one go (candidate files, engine SW over K1 incl. its DB open, selection, engine
# SW + 3D on the final 1000, python overhead; Foldseek prefilter + union for the union pipelines). Fresh directories per
# run (no cached stage outputs). Stage 1 (scan, 0.02 ms/query at 0.5 M, phase 3) is not included.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q; O=$W/phase8/e2e; mkdir -p $O
FS=/home/noahh/programs/foldseek/bin/foldseek; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; X=$W/scratch/fsg_500000; E=/dev/shm/zerop_master/e2e
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpu_$(date +%H%M).csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu_$(date +%H%M).csv
bash $W/jobs/p8s_build.sh || exit 1
V=dump50k.sum0.5-wccn0.1+csls@500000
mid() {  # mid NAME TAG K1 VARIANT
  rm -rf $E/$1; MIDDLE_DIR=$E/$1 MID_VARIANTS=$4 $P middle2.py "$2" $3 /dev/shm/zerop_master/p8s_500000/afdb $QDB $E/$1/res.json > $E/$1.log 2>&1 || return 1; }
run() {  # run NAME CMD... : timed, appends to $O/e2e.tsv
  local n=$1; shift; grep -q "^$n	" $O/e2e.tsv 2>/dev/null && return 0; mkdir -p $E
  local t0=$(date +%s.%N); "$@" || return 1; local t1=$(date +%s.%N)
  printf "%s\t%.3f\t%.2f\t%s\n" $n $(echo "$t1 - $t0" | bc) $(echo "($t1 - $t0) * 1000 / 300" | bc -l) "$(cut -d' ' -f1-3 /proc/loadavg)" >> $O/e2e.tsv
  cp $E/$n/res.json $O/$n.res.json 2>/dev/null; rm -rf $E/$n $E/$n.*; }
kmer_union() {  # kmer_union NAME
  local n=$1; mkdir -p $E/$n; $FS prefilter $S/q_ss $X/m_ss $E/$n/kp --sub-mat 'aa:3di.out,nucl:3di.out' --seed-sub-mat 'aa:3di.out,nucl:3di.out' -s 9.5 -k 0 --target-search-mode 0 --k-score seq:2147483647,prof:2147483647 --alph-size aa:21,nucl:5 --max-seq-len 65535 --max-seqs 20000 --split 0 --split-mode 2 --split-memory-limit 0 -c 0 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --diag-score 1 --exact-kmer-matching 0 --mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 --min-ungapped-score 30 --add-self-matches 0 --spaced-kmer-mode 1 --db-load-mode 0 --pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 --threads 16 > $E/$n/fs.log 2>&1 || return 1
  $FS createtsv $S/q $X/m $E/$n/kp $E/$n/k.tsv --threads 16 >> $E/$n/fs.log 2>&1 || return 1
  $P make_union_dump.py e2e_$n@500000 20000 $V vec:$V:10000 tsv:$E/$n/k.tsv:10000 > /dev/null || return 1
  mid $n e2e_$n@500000 20000 swn || return 1; rm -f contam/e2e_$n@500000.npz; }
gpu_union() {  # gpu_union NAME
  local n=$1; mkdir -p $E/$n; $FG ungappedprefilter $S/q_ss $X/mpad_ss $E/$n/gp --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 > $E/$n/fs.log 2>&1 || return 1
  $FG createtsv $S/q $X/mpad $E/$n/gp $E/$n/g.tsv --threads 16 >> $E/$n/fs.log 2>&1 || return 1
  $P make_union_dump.py e2e_$n@500000 20000 $V vec:$V:10000 tsv:$E/$n/g.tsv:10000 > /dev/null || return 1
  mid $n e2e_$n@500000 20000 swn || return 1; rm -f contam/e2e_$n@500000.npz; }
for r in 1 2; do
  run default_K1000_r$r mid default_K1000_r$r $V 1000 vec || exit 1
  run fast_K500_r$r mid fast_K500_r$r $V 500 vec || exit 1
  run middle10k_r$r mid middle10k_r$r $V 10000 swn || exit 1
  run middle20k_r$r mid middle20k_r$r $V 20000 swn || exit 1
  run union_gpupref20k_r$r gpu_union union_gpupref20k_r$r || exit 1
  run union_kmer20k_r$r kmer_union union_kmer20k_r$r || exit 1
done
exit 0
