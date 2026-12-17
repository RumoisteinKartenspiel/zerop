#!/bin/bash
# TIMEOUT: 28800
# NOSTEAL
# X1 at 7.5 M (owner 2026-12-17, 1 B-databank byte budget): Stage 1 from 64 B / 32 B ITQ sign codes of the M2 vector
# (sum0.5+csls, no labels), exact M2 score recomputed only for a code shortlist (2lvl ...@FRAC: 0.004 = 30k, 0.0015 = 11k
# entries per query), and codes only (no recompute). Middle stage (10k -> SW -> 3D on 3k) as S1; P@100/P@1000 under the
# 0p-TM truth (e_paired) and the independent TM-align truth (e_tm pooled, new pairs only).
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
export CUDA_VISIBLE_DEVICES=7
L=$(cut -d' ' -f1 /proc/loadavg); TH=$(python3 -c "print(min(50,max(8,int(192-$L-16))))"); export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH
O=$W/e_review/x1; mkdir -p $O
MS="2lvl:sum0.5-itq512a+csls>sum0.5+csls@0.004 2lvl:sum0.5-itq512a+csls>sum0.5-pca256i8+csls@0.004 2lvl:sum0.5-itq512a+csls>sum0.5+csls@0.0015 2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004 sum0.5-itq512a+csls"
for m in $MS; do
  [ -s "contam/dump50k.$m@all.npz" ] || nice -n 19 $P scale_recall.py $O/x1_recall_75M.json --csls-ref 20000 --csls-k 5 --budgets 1000,5000,10000 --sizes all --methods "$m" --dump-top contam/dump50k --dump-n 300 > $O/x1_recall_75M_$(safe "$m").log 2>&1 || echo "recall $m failed" >> $O/notes.txt
done
# mid_run writes middle2_75M_<method>_r3d3000.json into $O
for m in $MS; do [ -s "contam/dump50k.$m@all.npz" ] && { mid_run "$m" all "3000" || echo "FAILED mid $m" >> $O/notes.txt; }; done
nice -n 19 $P e_paired.py $O/x1_paired_75M.json 75M '(itq512a\+csls>sum0\.5(-pca256i8)?\+csls|itq256a\+csls>sum0\.5\+csls|sum0\.5-itq512a\+csls@|sum0\.5\+csls@all_K10000_swn_r3d3000)' fs_gpu_default_all,fs_gpu_ms10k_all,fs_gpu_einf_all > $O/x1_paired_75M.txt 2>&1
cd $W/phase1; nice -n 19 $P e_tm.py pooled $W/e_review/e3/pooled_tm.json $TH > $O/x1_pooled_tm.log 2>&1 && cp $W/e_review/e3/pooled_tm.json $W/e_review/e3/pooled_tm_$(date -u +%m%d_%H%M).json
date -u +%FT%TZ > $O/AFDB_DONE; exit 0
