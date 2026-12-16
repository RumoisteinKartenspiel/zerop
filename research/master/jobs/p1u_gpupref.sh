# TIMEOUT: 14400
# Cheaper first pass for the union pipeline: Foldseek-GPU's ungapped prefilter alone (no alignment; foldseek-gpu da3e122,
# GPU of this lane, 16 threads) as the candidate source instead of the CPU k-mer prefilter (295 ms/query at 5 M on a loaded
# machine), max-seqs 20000, at 0.5 M and 5 M, timed (3 repeats at 5 M). Then WCCN vector 10k + GPU prefilter 10k, budget 20k,
# our middle stage, at 0.5 M and 5 M (5 M candidates expanded on disk, one expansion at a time).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; F=/dev/shm/zerop_master/fs_fixed; O=$W/phase8/fs_gpu_xlane; mkdir -p $O
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpupref_gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpupref_gpu.csv
gpref() {  # gpref N REP
  local n=$1 r=$2 X=$W/scratch/fsg_$1; local t=gpref20k_${n}_r$r; [ -s $O/$t.time.json ] && return 0
  rm -rf $X/gp_$t*; local t0=$(date +%s.%N)
  $FG ungappedprefilter $S/q_ss $X/mpad_ss $X/gp_$t --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 > $O/$t.log 2>&1 || return 1
  local t1=$(date +%s.%N); echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\"}" > $O/$t.time.json
  if [ $r = 1 ]; then $FG createtsv $S/q $X/mpad $X/gp_$t $F/gpref20k_$n.tsv.tmp --threads 16 >> $O/$t.log 2>&1 && mv $F/gpref20k_$n.tsv.tmp $F/gpref20k_$n.tsv || return 1; fi
  rm -rf $X/gp_$t*; }
mk() { [ -s contam/$1.npz ] || $P make_union_dump.py "$@" || return 1; }
gpref 500000 1 || exit 1; for r in 1 2 3; do gpref 5000000 $r || exit 1; done
bash $W/jobs/p8s_build.sh || exit 1
V=dump50k.sum0.5-wccn0.1+csls@500000
mk u20_wccn10k_gp10k@500000 20000 $V vec:$V:10000 tsv:$F/gpref20k_500000.tsv:10000 || exit 1
[ -s middle2_test_u20_wccn10k_gp10k_K20000.json ] || $P middle2.py "u20_wccn10k_gp10k@500000" 20000 /dev/shm/zerop_master/p8s_500000/afdb $QDB middle2_test_u20_wccn10k_gp10k_K20000.json || exit 1
V=dump50k.sum0.5-wccn0.1+csls@5000000; m=dump50k.u20_wccn10k_gp10k
mk $m@5000000 20000 $V vec:$V:10000 tsv:$F/gpref20k_5000000.tsv:10000 || exit 1
o=middle2_test_${m}_5M_K20000.json
if [ ! -s $o ]; then X=$W/scratch/mbg_5M; mkdir -p $X
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 70 ] && [ ! -s $X/afdb.meta ]; do sleep 60; done
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/$m@5000000.npz')['top'][:, :20000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || exit 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
  MIDDLE_DIR=/dev/shm/zerop_master/p1u5 $P middle2.py "$m@5000000" 20000 $X/afdb $QDB $o || exit 1
  rm -rf $X /dev/shm/zerop_master/p1u5/$m@5000000_*.cands
fi
exit 0
