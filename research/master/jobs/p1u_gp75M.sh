# TIMEOUT: 18000
# 7.5 M (all entries) point of the fastest union pipeline: Foldseek-GPU ungapped prefilter (max-seqs 20000, timed) on a padded
# DB of the full set (built here on disk from fs_scale/m_all), union WCCN 10k + GPU prefilter 10k, our middle stage over 20k,
# 3D on the top 1000 and on the top 3000 (MID_R3D_N). Candidates expanded on disk one run at a time (guard on work dir size).
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; F=/dev/shm/zerop_master/fs_fixed; O=$W/phase8/fs_gpu_xlane; G=$W/scratch/fsg_all
mkdir -p $G $O; nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gp75_gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gp75_gpu.csv
if [ ! -s $G/mpad.done ]; then rm -rf $G/mpad*; $FG makepaddedseqdb $S/m_all $G/mpad --threads 16 > $G/prep.log 2>&1 || exit 1; echo ok > $G/mpad.done; fi
if [ ! -s $F/gpref20k_all.tsv ]; then rm -rf $G/gp*; t0=$(date +%s.%N)
  $FG ungappedprefilter $S/q_ss $G/mpad_ss $G/gp --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 > $O/gpref20k_all.log 2>&1 || exit 1
  t1=$(date +%s.%N); echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\"}" > $O/gpref20k_all_r1.time.json
  $FG createtsv $S/q $G/mpad $G/gp $F/gpref20k_all.tsv.tmp --threads 16 >> $O/gpref20k_all.log 2>&1 && mv $F/gpref20k_all.tsv.tmp $F/gpref20k_all.tsv || exit 1; rm -rf $G/gp*
fi
V=dump50k.sum0.5-wccn0.1+csls@all; m=dump50k.u20_wccn10k_gp10k
[ -s contam/$m@all.npz ] || $P make_union_dump.py $m@all 20000 $V vec:$V:10000 tsv:$F/gpref20k_all.tsv:10000 || exit 1
rm -rf $G   # padded DB no longer needed (frees disk before the expansion)
X=$W/scratch/mbg_75M; mkdir -p $X
if [ ! -s middle2_test_u20_wccn10k_gp10k_75M_K20000_r3d3000.json ]; then
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 70 ] && [ ! -s $X/afdb.meta ]; do sleep 60; done
  [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/$m@all.npz')['top'][:, :20000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" && mv $X/ids.txt.tmp $X/ids.txt; } || exit 1
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
  for n in 1000 3000; do o=middle2_test_u20_wccn10k_gp10k_75M_K20000$( [ $n = 1000 ] || echo _r3d$n ).json
    [ -s $o ] || MIDDLE_DIR=/dev/shm/zerop_master/p1u5 MID_R3D_N=$n $P middle2.py "$m@all" 20000 $X/afdb $QDB $o || exit 1; done
  rm -rf $X /dev/shm/zerop_master/p1u5/$m@all_*.cands
fi
exit 0
