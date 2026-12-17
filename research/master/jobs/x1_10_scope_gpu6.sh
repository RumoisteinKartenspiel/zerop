#!/bin/bash
# TIMEOUT: 14400
# NOSTEAL
# X1/X2 (owner 2026-12-17, "think about the 1 B structure databank: B/res first"): SCOPe40 TEST ROC5 when the database keeps
# only 64 B / 32 B sign codes for Stage 1 (exact M2 score recomputed only for a code shortlist) and lossy Calpha coordinates
# (h_codec closed-loop codec, delta 0.37 / 0.45 / 0.6) for descriptors + 3D rescoring. Engine runs with --cands-tsv
# (Stage-1 lists from phase2/x1_cands.py), gate 35, tm-fast1, K = 1000, as M2 (fe6_all_k1000_m2_g35_tmf).
export CUDA_VISIBLE_DEVICES=6
W=/home/noahh/frontier_testbed/zerop_master; P=/home/noahh/frontier_testbed/env/bin/python; E=$W/bin_fe/zerop_fe_gpu_v6
O=$W/e_review/x1; X=/dev/shm/zerop_master/x1; C2=/dev/shm/zerop_master/p2; HD=/dev/shm/zerop_master/h_codec/db; mkdir -p $O $X
L=$(cut -d' ' -f1 /proc/loadavg); TH=$(python3 -c "print(min(50,max(8,int(192-$L-16))))")
export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH TMPDIR=/dev/shm/zerop_master/tmp
cd $W/phase2
bash $W/jobs/p2_inputs.sh || exit 1
[ -s $X/x1_recall.json ] || nice -n 19 $P x1_cands.py $X 1000 > $O/x1_cands.log 2>&1 || exit 1
cp $X/x1_recall.json $O/
run() { # TAG CANDS [DB]
  local db=""; [ -n "$3" ] && db="--db $3"
  nice -n 19 $W/jobs/runjob.sh $O $1 $E all --topk 1000 --cands-tsv $2 $db --gate-thresh 35 --tm-fast1 || echo "run $1 failed" >> $O/notes.txt
}
run x1_ctrl_m2cands $C2/cands_sxcs_k1000.tsv
for m in c512_k1000 c512_s1500_k1000 c512_s3000_k1000 c256_k1000 c256_s3000_k1000 c512_s3000_p256i8_k1000 p256i8_k1000; do run x1_$m $X/$m.tsv; done
for d in d0.37_b8 d0.45_b8 d0.6_b8; do run x1_lossy_${d}_m2cands $C2/cands_sxcs_k1000.tsv $HD/$d/db; done
for d in d0.45_b8 d0.6_b8; do run x1_lossy_${d}_c512_s3000 $X/c512_s3000_k1000.tsv $HD/$d/db; done
run x1_lossy_d0.45_b8_c256_s3000 $X/c256_s3000_k1000.tsv $HD/d0.45_b8/db
T=""; for t in x1_ctrl_m2cands x1_c512_k1000 x1_c512_s1500_k1000 x1_c512_s3000_k1000 x1_c256_k1000 x1_c256_s3000_k1000 x1_c512_s3000_p256i8_k1000 x1_p256i8_k1000 \
  x1_lossy_d0.37_b8_m2cands x1_lossy_d0.45_b8_m2cands x1_lossy_d0.6_b8_m2cands x1_lossy_d0.45_b8_c512_s3000 x1_lossy_d0.6_b8_c512_s3000 x1_lossy_d0.45_b8_c256_s3000; do
  [ -s /dev/shm/zerop_master/runs/$t.tsv ] && T="$T $t"; done
nice -n 19 $P $W/bin/headline.py $O/headline_x1 x1_ctrl_m2cands fe6_all_k1000_m2_g35_tmf_r1 fs:/dev/shm/zerop_master/v2/v2_scope_diag_r3d_r1.tsv:2 -- $T > $O/headline_x1.log 2>&1 || echo "headline failed" >> $O/notes.txt
nice -n 19 $P $W/phase2/x1_tmerr.py $O/tm_error.json x1_ctrl_m2cands x1_lossy_d0.37_b8_m2cands x1_lossy_d0.45_b8_m2cands x1_lossy_d0.6_b8_m2cands > $O/tm_error.log 2>&1 || echo "tmerr failed" >> $O/notes.txt
date -u +%FT%TZ > $O/SCOPE_DONE; exit 0
