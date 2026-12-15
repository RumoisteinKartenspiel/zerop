# TIMEOUT: 21600
# coordinator 23:35: larger union budget. Candidate sources: our vectors (sum / DEV-WCCN / label-free wtm, + CSLS) and
# Foldseek's own 3Di k-mer prefilter (CPU `foldseek prefilter`, -s 9.5, max-seqs 20000, the exact parameters of its
# search; no alignment, so the list is not cut by the E-value). Budgets 10k and 20k, then our middle stage
# (SW over all -> top 1000 by SW/sqrt(min L) -> 3D). 0.5 M first (p8s_500000 DB), then 5 M (candidates expanded on disk).
# Foldseek DBs: scratch/fsg_* (built by p8_fsgpu with every component subset; correct names). Rerunnable.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
FS=/home/noahh/programs/foldseek/bin/foldseek; S=/dev/shm/zerop_master/fs_scale; F=/dev/shm/zerop_master/fs_fixed
kmer() {  # kmer N -> $F/kmer20k_N.tsv (query, target, prefilter score, diagonal)
  local n=$1 X=$W/scratch/fsg_$1; local o=$F/kmer20k_$n.tsv; [ -s $o ] && return 0
  [ -s $X/m_ss.index ] || { echo "missing $X/m_ss"; return 1; }
  rm -rf $X/kpref*; local t0=$(date +%s.%N)
  $FS prefilter $S/q_ss $X/m_ss $X/kpref --sub-mat 'aa:3di.out,nucl:3di.out' --seed-sub-mat 'aa:3di.out,nucl:3di.out' -s 9.5 -k 0 --target-search-mode 0 --k-score seq:2147483647,prof:2147483647 --alph-size aa:21,nucl:5 --max-seq-len 65535 --max-seqs 20000 --split 0 --split-mode 2 --split-memory-limit 0 -c 0 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --diag-score 1 --exact-kmer-matching 0 --mask 0 --mask-prob 0.999995 --mask-lower-case 1 --mask-n-repeat 6 --min-ungapped-score 30 --add-self-matches 0 --spaced-kmer-mode 1 --db-load-mode 0 --pca substitution:1.100,context:1.400 --pcb substitution:4.100,context:5.800 --threads 16 > $W/phase1/kmer20k_$n.log 2>&1 || return 1
  local t1=$(date +%s.%N); echo "{\"prefilter_wall_s\": $(echo "$t1 - $t0" | bc), \"threads\": 16, \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\"}" > $W/phase1/kmer20k_$n.time.json
  $FS createtsv $S/q $X/m $X/kpref $o.tmp --threads 16 >> $W/phase1/kmer20k_$n.log 2>&1 && mv $o.tmp $o || return 1; rm -rf $X/kpref*; }
mk() { [ -s contam/$1.npz ] || $P make_union_dump.py "$@" || return 1; }
mid05() { [ -s middle2_test_$1_K$2.json ] || $P middle2.py "$1@500000" $2 /dev/shm/zerop_master/p8s_500000/afdb $QDB middle2_test_$1_K$2.json || return 1; }
mid5M() {  # mid5M TAG K1 (TAG = contam/TAG@5000000.npz)
  local m=$1 k=$2; local o=middle2_test_${m}_5M_K$k.json; [ -s $o ] && return 0
  local X=$W/scratch/mb5_$(echo $m | tr -c "a-zA-Z0-9\n" _); mkdir -p $X
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/$m@5000000.npz')['top'][:, :$k]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || return 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || return 1
  MIDDLE_DIR=/dev/shm/zerop_master/p1u5 $P middle2.py "$m@5000000" $k $X/afdb $QDB $o || return 1
  rm -rf $X; rm -f /dev/shm/zerop_master/p1u5/$m@5000000_*.cands; }
bash $W/jobs/p8s_build.sh || exit 1
kmer 500000 || exit 1; K=$F/kmer20k_500000.tsv
for v in sum0.5+csls sum0.5-wccn0.1+csls sum0.5-wtm0.1+csls; do V=dump50k.$v@500000; s=$(echo $v | cut -d+ -f1 | sed 's/sum0.5-//;s/sum0.5/sum/;s/0.1//')
  mk u20_${s}10k_km10k@500000 20000 $V vec:$V:10000 tsv:$K:10000 || exit 1; mid05 u20_${s}10k_km10k 20000 || exit 1; done
V=dump50k.sum0.5-wccn0.1+csls@500000
mk u10_wccn5k_km5k@500000 10000 $V vec:$V:5000 tsv:$K:5000 || exit 1; mid05 u10_wccn5k_km5k 10000 || exit 1
mk u20_km20k@500000 20000 none tsv:$K:20000 || exit 1; mid05 u20_km20k 20000 || exit 1
mk u20_wccn20k@500000 20000 $V vec:$V:20000 || exit 1; mid05 u20_wccn20k 20000 || exit 1
kmer 5000000 || exit 1; K=$F/kmer20k_5000000.tsv
for v in sum0.5-wccn0.1+csls sum0.5-wtm0.1+csls; do V=dump50k.$v@5000000; s=$(echo $v | cut -d+ -f1 | sed 's/sum0.5-//;s/0.1//')
  mk dump50k.u20_${s}10k_km10k@5000000 20000 $V vec:$V:10000 tsv:$K:10000 || exit 1; mid5M dump50k.u20_${s}10k_km10k 20000 || exit 1; done
V=dump50k.sum0.5-wccn0.1+csls@5000000
mk dump50k.u20_km20k@5000000 20000 none tsv:$K:20000 || exit 1; mid5M dump50k.u20_km20k 20000 || exit 1
mk dump50k.u10_wccn5k_km5k@5000000 10000 $V vec:$V:5000 tsv:$K:5000 || exit 1; mid5M dump50k.u10_wccn5k_km5k 10000 || exit 1
exit 0
