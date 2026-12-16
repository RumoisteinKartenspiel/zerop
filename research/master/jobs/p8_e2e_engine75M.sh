# TIMEOUT: 14400
# End-to-end timed GPU-prefilter union pipeline at 7.5 M (all entries): Foldseek-GPU ungapped prefilter on the 7.5 M padded
# DB (built here from fs_scale/m_all, removed at the end), union with the WCCN vector top 10k, engine v7 (K1 20000, 3D on
# the top 3000 / 5000). The engine runs on a DB holding the union's AFDB candidates, expanded from the compact store between
# the timed parts (stands in for the resident 7.5 M DB; its size only changes the DB open). Timed = prefilter + union +
# candidate files + engine. Borrowed A40 (recorded), 2 repeats. r1 hit lists go to p1u5 for the 7.5 M table.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
O=$W/phase8/e2e; E=/dev/shm/zerop_master/e2e75; mkdir -p $O $E; ENG=$W/bin_fe/zerop_fe_gpu_v7; SDB=/home/noahh/frontier_testbed/data/prep/db/scope40
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; G=$W/scratch/fsg75e; R=/dev/shm/zerop_master/p1u5; mkdir -p $G
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpu_eng75M_$(date +%H%M).csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu_eng75M_$(date +%H%M).csv
V=dump50k.sum0.5-wccn0.1+csls@all; XA=$W/scratch/e2e75M_afdb; mkdir -p $XA
if [ ! -s $G/mpad.done ]; then rm -rf $G/mpad*; $FG makepaddedseqdb $S/m_all $G/mpad --threads 16 > $G/prep.log 2>&1 || exit 1; echo ok > $G/mpad.done; fi
for N in 3000 5000; do for r in 1 2; do nm=union_gp20k_w$((N/1000))k_75M_r$r; grep -q "^eng_${nm}	" $O/e2e_engine.tsv 2>/dev/null && continue
  rm -rf $E/*; t0=$(date +%s.%N)
  $FG ungappedprefilter $S/q_ss $G/mpad_ss $E/gp --sub-mat 'aa:3di.out,nucl:3di.out' -c 0 -e 1.79769e+308 --cov-mode 0 --comp-bias-corr 1 --comp-bias-corr-scale 0.15 --min-ungapped-score 30 --mask-n-repeat 6 --max-seqs 20000 --db-load-mode 0 --gpu 1 --prefilter-mode 0 --threads 16 > $E/gp.log 2>&1 || exit 1
  $FG createtsv $S/q $G/mpad $E/gp $E/gp.tsv --threads 16 >> $E/gp.log 2>&1 || exit 1
  $P make_union_dump.py e2e75_u@all 20000 $V vec:$V:10000 tsv:$E/gp.tsv:10000 > /dev/null || exit 1
  $P $W/phase8/e2e_cands.py e2e75_u@all 20000 $E/cu || exit 1; t1=$(date +%s.%N)
  if [ ! -s $XA/afdb.meta ]; then   # not timed: stands in for the resident DB
    while [ $(du -s --block-size=1G $W | cut -f1) -gt 75 ]; do sleep 60; done
    $P -c "
import numpy as np
t = np.load('contam/e2e75_u@all.npz')['top']; u = np.unique(t[t >= 0]); np.savetxt('$XA/ids.txt', u, fmt='%d'); print(len(u))" > $XA/ids.log || exit 1
    while pgrep -u $(id -u) -f "zerop_compact_v1 expand" > /dev/null; do sleep 30; done   # one expansion at a time (each holds ~200 GB RAM; a third was OOM-killed 02:45)
    ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $XA/ids.txt $XA/afdb --gpu > $XA/expand.log 2>&1 || exit 1
  fi
  t2=$(date +%s.%N)
  for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$XA/afdb
    $ENG search $QDB $db $E/hits_$part.tsv --cands-tsv $E/cu_$part.cands --topk 20000 --max-out 1000 --no-exclude-self --rescore3d --tm-fast1 --rescore-topn $N $STOCK --timing-json $O/${nm}_$part.timing.json > $E/$part.log 2>&1 || exit 1
  done; t3=$(date +%s.%N); tt=$(echo "$t1 - $t0 + $t3 - $t2" | bc)
  printf "%s\t%.3f\t%.2f\t%s\t%s\n" eng_$nm $tt $(echo "$tt * 1000 / 300" | bc -l) "$(cut -d' ' -f1-3 /proc/loadavg)" "7.5 M: GPU prefilter + union + K1 20000, 3D on $N (prefilter+union $(echo "$t1 - $t0" | bc) s)" >> $O/e2e_engine.tsv
  [ $r = 1 ] && for part in scope afdb; do cp $E/hits_$part.tsv $R/e2e_eng_gp20k_w$((N/1000))k@all_K0_swn_$part.r3d.tsv; done
  rm -f contam/e2e75_u@all.npz
done; done
rm -rf $E $XA $G
exit 0
