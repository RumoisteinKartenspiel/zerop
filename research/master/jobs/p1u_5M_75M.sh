# TIMEOUT: 18000
# Union candidate pipelines at 5 M (all three sources) and 7.5 M (all entries; SCOPe labels only, no structure truth there):
# WCCN vector + Foldseek-GPU max-seqs-10k hits + Foldseek 3Di k-mer prefilter, 20k budget -> our middle stage. Candidates
# expanded on disk one run at a time (~50 GB), removed afterwards. Queued behind p1u_big on the same lane (disk).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
FS=/home/noahh/programs/foldseek/bin/foldseek; S=/dev/shm/zerop_master/fs_scale; F=/dev/shm/zerop_master/fs_fixed
mk() { [ -s contam/$1.npz ] || $P make_union_dump.py "$@" || return 1; }
midbig() {  # midbig TAG N K1 SFX  (TAG = contam/TAG@N.npz)
  local m=$1 n=$2 k=$3 sfx=$4; local o=middle2_test_${m}_${sfx}_K$k.json; [ -s $o ] && return 0
  local X=$W/scratch/mbu_$(echo $m$sfx | tr -c "a-zA-Z0-9\n" _); mkdir -p $X
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 70 ]; do sleep 60; done   # one big expansion at a time (work dir <= 130 GB)
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/$m@$n.npz')['top'][:, :$k]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || return 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || return 1
  MIDDLE_DIR=/dev/shm/zerop_master/p1u5 $P middle2.py "$m@$n" $k $X/afdb $QDB $o || return 1
  rm -rf $X; rm -f /dev/shm/zerop_master/p1u5/$m@${n}_*.cands; }
V=dump50k.sum0.5-wccn0.1+csls@5000000; G=$W/scratch/fsg_5000000/fsgpu_ms10k_5000000.tsv; K=$F/kmer20k_5000000.tsv
[ -s $K ] && [ -s $G ] || { echo "missing 5 M lists"; exit 1; }
mk dump50k.u20_wccn7k_fsg7k_km7k@5000000 20000 $V vec:$V:7000 tsv:$G:7000 tsv:$K:7000 || exit 1; midbig dump50k.u20_wccn7k_fsg7k_km7k 5000000 20000 5M || exit 1
K=$F/kmer20k_all.tsv
if [ ! -s $K ]; then rm -rf $W/scratch/kpref_all*; t0=$(date +%s.%N)
  $FS prefilter $S/q_ss $S/m_all_ss $W/scratch/kpref_all --sub-mat 'aa:3di.out,nucl:3di.out' --seed-sub-mat 'aa:3di.out,nucl:3di.out' -s 9.5 -k 0 --target-search-mode 0 --k-score seq:2147483647,prof:2147483647 --alph-size aa:21,nucl:5 --max-seq-len 65535 --max-seqs 20000 --split 0 --split-mode 2 --split-memory-limit 0 -c 0 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --diag-score 1 --exact-kmer-matching 0 --mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 --min-ungapped-score 30 --add-self-matches 0 --spaced-kmer-mode 1 --db-load-mode 0 --pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 --threads 16 > $W/phase1/kmer20k_all.log 2>&1 || exit 1
  t1=$(date +%s.%N); echo "{\"prefilter_wall_s\": $(echo "$t1 - $t0" | bc), \"threads\": 16, \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\"}" > $W/phase1/kmer20k_all.time.json
  $FS createtsv $S/q $S/m_all $W/scratch/kpref_all $K.tmp --threads 16 >> $W/phase1/kmer20k_all.log 2>&1 && mv $K.tmp $K || exit 1; rm -rf $W/scratch/kpref_all*
fi
V=dump50k.sum0.5-wccn0.1+csls@all
mk dump50k.u20_wccn10k_km10k@all 20000 $V vec:$V:10000 tsv:$K:10000 || exit 1; midbig dump50k.u20_wccn10k_km10k all 20000 75M || exit 1
exit 0
