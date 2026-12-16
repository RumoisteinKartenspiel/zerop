# TIMEOUT: 10800
# (FINAL timings on GPU 6, lane zerop, quiet machine after 05:31; output phase8/e2e_gpu6; all 0.5 M pipelines incl. fast / sensitive / 3D 5k)
# End-to-end timed runs with the middle stage inside the engine (zerop_fe_gpu_v7 --rescore-topn N: SW over all K1
# candidates, 3D on the top N per query by SW/sqrt(min L), output top 1000 by final score), 0.5 M, 300 TEST queries,
# borrowed A40 (GPU recorded), 2 repeats. Timed: engine calls (SCOPe part + AFDB part, incl. DB open) and, for the union
# pipeline, Foldseek-GPU prefilter + union + candidate files. Not timed: Stage 1 (vector top K, 0.02 ms/query, phase 3) and
# writing the vector candidate files (an in-memory hand-off in a tool). Hit lists go to p1f2 for the two-truths tables.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q; O=$W/phase8/e2e_gpu6; mkdir -p $O; E=/dev/shm/zerop_master/e2e_gpu6; mkdir -p $E
ENG=$W/bin_fe/zerop_fe_gpu_v8; SDB=/home/noahh/frontier_testbed/data/prep/db/scope40; ADB=/dev/shm/zerop_master/p8s_500000/afdb
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; X=$W/scratch/fsg_500000; R=/dev/shm/zerop_master/p1f2
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpu_eng_$(date +%H%M).csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu_eng_$(date +%H%M).csv
bash $W/jobs/p8s_build.sh || exit 1
V=dump50k.sum0.5-wccn0.1+csls@500000
eng() {  # eng NAME CANDPREFIX K N
  local n=$1 c=$2 k=$3 N=$4
  for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$ADB
    $ENG search $QDB $db $E/${n}_$part.tsv --cands-tsv ${c}_$part.cands --topk $k --max-out 1000 --no-exclude-self --rescore3d --tm-fast1 --rescore-topn $N $STOCK --timing-json $O/${n}_$part.timing.json > $E/$n.$part.log 2>&1 || return 1
  done; }
row() { printf "%s\t%.3f\t%.2f\t%s\t%s\n" $1 $2 $(echo "$2 * 1000 / 300" | bc -l) "$(cut -d' ' -f1-3 /proc/loadavg)" "$3" >> $O/e2e_engine.tsv; }
keep() {  # keep NAME TAG : hit lists into p1f2 (r1 only) for the truth tables
  for part in scope afdb; do cp $E/${1}_$part.tsv $R/e2e_${2}_K0_swn_$part.r3d.tsv; done; }
for x in fast_K500:500:500 default:1000:1000 sensitive_K2000:2000:1000 middle10k:10000:1000 middle10k_w3k:10000:3000 middle10k_w5k:10000:5000; do nm=${x%%:*}; k=$(echo $x | cut -d: -f2); N=${x##*:}
  [ -s $E/c_$k.done ] || { $P $W/phase8/e2e_cands.py $V $k $E/c_$k && echo ok > $E/c_$k.done; } || exit 1
  for r in 1 2; do grep -q "^eng_${nm}_r$r	" $O/e2e_engine.tsv 2>/dev/null && continue
    t0=$(date +%s.%N); eng ${nm}_r$r $E/c_$k $k $N || exit 1; t1=$(date +%s.%N); row eng_${nm}_r$r $(echo "$t1 - $t0" | bc) "K1 $k, 3D on $N"
  done
done
for N in 3000 5000; do for r in 1 2; do nm=union_gp20k_w$((N/1000))k; grep -q "^eng_${nm}_r$r	" $O/e2e_engine.tsv 2>/dev/null && continue
  rm -rf $E/gp_$r*; t0=$(date +%s.%N)
  $FG ungappedprefilter $S/q_ss $X/mpad_ss $E/gp_$r --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 > $E/gp_$r.log 2>&1 || exit 1
  $FG createtsv $S/q $X/mpad $E/gp_$r $E/gp_$r.tsv --threads 16 >> $E/gp_$r.log 2>&1 || exit 1
  $P make_union_dump.py e2e_ug6_$r@500000 20000 $V vec:$V:10000 tsv:$E/gp_$r.tsv:10000 > /dev/null || exit 1
  $P $W/phase8/e2e_cands.py e2e_ug6_$r@500000 20000 $E/cu_$r || exit 1
  eng ${nm}_r$r $E/cu_$r 20000 $N || exit 1; t1=$(date +%s.%N); row eng_${nm}_r$r $(echo "$t1 - $t0" | bc) "GPU prefilter + union + K1 20000, 3D on $N"
  rm -rf $E/gp_$r* $E/cu_$r* contam/e2e_ug6_$r@500000.npz
done; done
rm -rf $E
exit 0
