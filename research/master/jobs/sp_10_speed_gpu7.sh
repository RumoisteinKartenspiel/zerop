#!/bin/bash
# TIMEOUT: 10800
# NOSTEAL
# SP (owner 2026-12-17, "queue both"): measured speed fixes for the compact 1 B configuration on one quiet A40 (GPU 7):
# zerop_compact_v2 expand (parallel writer, bit-identical) vs v1 on real 7.5 M batch unions (K 3k / 10k, B 1 / 30 / 300),
# z3 rerank vectors on the GPU vs CPU, rerank from a warm int8 PCA-256 copy in host RAM (phase1/sp_timing.py). Then the
# paper table is rebuilt (phase1/paper_table.py reads e_review/sp/sp_timing.json for its speed rows).
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
export CUDA_VISIBLE_DEVICES=7
L=$(cut -d' ' -f1 /proc/loadavg); TH=$(python3 -c "print(min(50,max(8,int(192-$L-16))))"); export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH
E=$W/e_review/sp; mkdir -p $E
for i in $(seq 1 60); do n=$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-compute-apps=pid --format=csv,noheader | grep -c .); [ "$n" = 0 ] && break; sleep 60; done
echo -e "$(date -u +%FT%TZ)\tgpu$CUDA_VISIBLE_DEVICES\tother_procs=$n\twaited_min=$i\tload=$(cut -d' ' -f1 /proc/loadavg)" >> $E/quiet.tsv
nice -n 19 $P sp_timing.py > $E/sp_timing.log 2>&1 || echo "sp_timing failed" >> $E/notes.txt
nice -n 19 $P paper_table.py > $E/paper_table.log 2>&1
date -u +%FT%TZ > $E/SP_DONE; exit 0
