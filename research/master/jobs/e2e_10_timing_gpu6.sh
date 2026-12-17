#!/bin/bash
# TIMEOUT: 14400
# NOSTEAL
# E2E (owner 2026-12-17: paper table with ms/query, compared with zerop v2 and Foldseek-GPU; sub-experiments +
# extrapolation where a full run does not fit). (1) per-stage timing of the compact 1 B configurations on one quiet A40
# (phase1/e2e_timing.py: code scan, featurize from the compact store, z3, cold PCA reads, batch sharing, 3Di bytes);
# (2) reduced middle stage at 7.5 M: SW on the top 3,000 (instead of 10,000) of the 32 B code shortlist, 3D on 1k / 3k,
# P@100/P@1000 under the 0p-TM truth (e_paired) and TM-align truth (e_tm pooled, new pairs), with its engine timing.
# Then the paper table (phase1/paper_table.py) is rebuilt.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
export CUDA_VISIBLE_DEVICES=6
L=$(cut -d' ' -f1 /proc/loadavg); TH=$(python3 -c "print(min(50,max(8,int(192-$L-16))))"); export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH
E=$W/e_review/e2e; mkdir -p $E
# quiet-GPU check (as e8): wait up to 1 h for no other compute process on this lane's GPU
for i in $(seq 1 60); do n=$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-compute-apps=pid --format=csv,noheader | grep -c .); [ "$n" = 0 ] && break; sleep 60; done
echo -e "$(date -u +%FT%TZ)\tgpu$CUDA_VISIBLE_DEVICES\tother_procs=$n\twaited_min=$i" >> $E/quiet.tsv
nice -n 19 $P e2e_timing.py > $E/e2e_timing.log 2>&1 || echo "e2e_timing failed" >> $E/notes.txt
# (2) reduced middle stage, 32 B code shortlist (x1 dump), K1 = 3000
m="2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004"; n=all; md=/dev/shm/zerop_master/s1_75M; X=$W/scratch/e2e_k3000; mkdir -p $X
if [ -s "contam/dump50k.$m@$n.npz" ]; then
  [ -s $X/ids.txt ] || $P -c "
import numpy as np
t = np.load('contam/dump50k.$m@$n.npz')['top'][:, :3000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt', u, fmt='%d'); print(len(u))
" > $X/ids.log
  t0=$(date +%s.%N)
  [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || echo "expand k3000 failed" >> $E/notes.txt
  echo "{\"method\": \"$m\", \"K1\": 3000, \"n_entries\": $(wc -l < $X/ids.txt), \"expand_s\": $(echo "$(date +%s.%N) - $t0" | bc)}" > $E/expand_k3000.json
  for r in 1000 3000; do o=$E/middle2_75M_$(safe "$m")_K3000_r3d$r.json; [ -s $o ] && continue
    MIDDLE_DIR=$md MID_R3D_N=$r nice -n 19 $P middle2.py "dump50k.$m@$n" 3000 $X/afdb $QDB $o > $o.log 2>&1 || echo "middle K3000 r3d$r failed" >> $E/notes.txt
    cp $md/dump50k.$m@${n}_K3000_*.timing.json $E/ 2>/dev/null
  done
  rm -rf $X
else echo "missing dump $m@$n (x1_20 not finished?)" >> $E/notes.txt; fi
nice -n 19 $P e_paired.py $E/e2e_paired_75M.json 75M 'itq256a\+csls>sum0\.5\+csls@0\.004@all_K(3000|10000)' fs_gpu_default_all,fs_gpu_ms10k_all,fs_gpu_einf_all > $E/e2e_paired_75M.txt 2>&1
# TM-align truth for new pairs (incremental cache); skip when the 04:00 cut is near
[ $(date +%s) -lt $(( $(cat /home/noahh/frontier_testbed/queue/DEADLINE) - 10*3600 )) ] && { while pgrep -f "e_tm.py pooled" > /dev/null; do sleep 120; done; cd $W/phase1; nice -n 19 $P e_tm.py pooled $W/e_review/e3/pooled_tm.json $TH > $E/e2e_pooled_tm.log 2>&1; }
cd $W/phase1; nice -n 19 $P paper_table.py > $E/paper_table.log 2>&1
date -u +%FT%TZ > $E/E2E_DONE; exit 0
