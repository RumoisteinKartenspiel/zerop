# TIMEOUT: 18000
# NOSTEAL
# H6 / T2 (owner 2026-12-17: 1 B hypotheses): alignment-free diagonal-band score (fp16 tensor-core matmul of the 55-D
# residue features + per-diagonal Kadane, no DP) vs int8 Smith-Waterman, on M2's Stage-1 candidates, SCOPe40 TEST.
# (1) ranking quality: band scores on the top-1,000 vs SW-only and SW + 3D (M2); (2) as a pre-filter: top-3,000 ->
# band -> top-1,000 -> engine SW + 3D, vs M2 at K 1,000 / 2,000. Throughput in pairs/s and cells/s.
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
O=$W/e_review/h1b; X=/dev/shm/zerop_master/h1b; mkdir -p $O $O/rec $X; cd $W/phase1
E=$W/bin_fe/zerop_fe_gpu_v6; TQ=$W/phase0/split/scope11202_test.txt; V2D=/dev/shm/zerop_master/v2
[ -s $X/scope_m2_b0.tsv ] || $P h1b_prf.py cands scope m2 0 1 1000 $X/scope_m2_b0.tsv > $O/t2_cands1k.log 2>&1
[ -s $X/scope_m2_b0_k3000.tsv ] || $P h1b_prf.py cands scope m2 0 1 3000 $X/scope_m2_b0_k3000.tsv > $O/t2_cands3k.log 2>&1
[ -s $O/t2_band_k1000.json ] || { $P h1b_band.py $X/scope_m2_b0.tsv 1000 1000 $X/band_k1000 test > $O/t2_band_k1000.log 2>&1 && cp $X/band_k1000.json $O/t2_band_k1000.json; }
[ -s $O/t2_band_k3000.json ] || { $P h1b_band.py $X/scope_m2_b0_k3000.tsv 3000 1000 $X/band_k3000 test > $O/t2_band_k3000.log 2>&1 && cp $X/band_k3000.json $O/t2_band_k3000.json; }
# SW only (no 3D) on the same 1,000 candidates; band pre-filter -> SW + 3D
$W/jobs/runjob.sh $O h1b_scope_m2_sw_only $E all --r3d 0 --topk 1000 --cands-tsv $X/scope_m2_b0.tsv --gate-thresh 35 || echo "sw-only failed" >> $O/notes.txt
[ -s $X/band_k3000.band3_cands.tsv ] && $W/jobs/runjob.sh $O h1b_scope_band3k_to1k $E $TQ --eval 0 --topk 1000 --cands-tsv $X/band_k3000.band3_cands.tsv --gate-thresh 35 --tm-fast1 || echo "band prefilter run failed" >> $O/notes.txt
$P $W/bin/headline.py $O/t2_headline fe6_all_k1000_m2_g35_tmf_r1 fs:$V2D/v2_scope_diag_r3d_r1.tsv:2 -- h1b_scope_m2_sw_only fs:$X/band_k1000.diag.tsv:2 \
  fs:$X/band_k1000.band3.tsv:2 fs:$X/band_k3000.band3.tsv:2 h1b_scope_band3k_to1k fe6_all_k2000_m2_g35_tmf_r1 > $O/t2_headline.log 2>&1 || echo "t2 headline failed" >> $O/notes.txt
$P $W/phase1/h1b_summary.py > $O/h1b_summary.log 2>&1
date -u +%FT%TZ > $O/T2_DONE; exit 0
