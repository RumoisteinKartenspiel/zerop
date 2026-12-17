# TIMEOUT: 21600
# NOSTEAL
# zerop v2 (upstream b369db8, 2026-12-17) on SCOPe40 and CATH S40 (owner 2026-12-17: compare the new upstream release;
# also on upstream's own preprint protocol). v2 defaults: int8, Stage-1 top-1000, --max-out 1000, cos-shift -20,
# --rescore3d on (MIT score sw*sqrt(TM_ms*lrLDDT)); GPU rows with the new diag Stage 1 (d256, 1 bit, persistent index).
# Rows: v2 CPU default (32 threads), v2 GPU tier0, v2 GPU diag (3D on / off); timing 3 repeats each.
# CATH: all 30,744 domains as queries (for upstream's unseen-topology panel), plus timed q1000 runs; 0p v1, M1, M2, M2w
# and Foldseek-GPU (default; max-seqs all -e inf) re-run on all CATH queries (earlier runs had only q1000).
# Then: upstream-protocol evaluation (ROC1/ROC5, fold-cluster bootstrap seed 20261107) and our protocol (TEST, q1000).
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
cd $D
v2_scope_db || exit 1
# Part 1 of 2 (SCOPe40, GPU 7). Owner 2026-12-17: small benchmarks first, as fast as possible; repeats 2-3 after the tables.
# ---------------- SCOPe40: all 11,211 queries vs 11,211 ----------------
S=$D/scope40; DI="--stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $S.diag_d256_b1.diagidx"
for r in 1; do
  rec v2_scope_cpu_r$r $D/v2_scope_cpu_r$r.tsv $Z search $S $S --threads $TH --topk 1000 --max-out 1000 -o $D/v2_scope_cpu_r$r.tsv --timing-json $O/rec/v2_scope_cpu_r$r.timing.json
  rec v2_scope_gput0_r$r $D/v2_scope_gput0_r$r.tsv $Z search $S $S $GPU_FLAGS --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_scope_gput0_r$r.tsv --timing-json $O/rec/v2_scope_gput0_r$r.timing.json
  rec v2_scope_diag_r3d_r$r $D/v2_scope_diag_r3d_r$r.tsv $Z search $S $S $GPU_FLAGS $DI --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_scope_diag_r3d_r$r.tsv --timing-json $O/rec/v2_scope_diag_r3d_r$r.timing.json
  rec v2_scope_diag_r$r $D/v2_scope_diag_r$r.tsv $Z search $S $S $GPU_FLAGS $DI --rescore3d off --topk 1000 --max-out 1000 -o $D/v2_scope_diag_r$r.tsv --timing-json $O/rec/v2_scope_diag_r$r.timing.json
  [ $r -gt 1 ] && rm -f "${D:?}"/v2_scope_*_r$r.tsv
done
# ---------------- evaluation ----------------
R=/dev/shm/zerop_master/runs; FS=/dev/shm/zerop_master/fs_scope
$P $W/phase1/v2_upstream_eval.py $O/upstream_scope.json scope v2_cpu=$D/v2_scope_cpu_r1.tsv v2_gpu_tier0=$D/v2_scope_gput0_r1.tsv \
  v2_gpu_diag_r3d=$D/v2_scope_diag_r3d_r1.tsv v2_gpu_diag=$D/v2_scope_diag_r1.tsv 0p_v1=$R/up_gpu_all_k1000_r3d1_aa1.4_1.tsv \
  M1=$R/fe6_all_k1000_m1_g35_tmf_r1.tsv M2=$R/fe6_all_k1000_m2_g35_tmf_r1.tsv M2w=$R/fe6_all_k1000_m2w_g35_tmf_r1.tsv \
  fsgpu_default=$FS/fsgpu_default_scope.tsv fsgpu_maxall_einf=$FS/fsgpu_maxall_einf_scope.tsv fs_exh_3diaa=$FS/fs_exh_aa.tsv.zst \
  --ref v2_cpu --ref 0p_v1 > $O/upstream_scope.log 2>&1 || echo "upstream scope eval failed" >> $O/notes.txt
# our protocol: SCOPe TEST (headline.py, same CIs as SUMMARY.md) and CATH q1000 (h_cath zeval)
$P $W/bin/headline.py $O/headline_v2 up_gpu_all_k1000_r3d1_aa1.4_1 fs:$FS/fsgpu_default_scope.tsv:2 -- fe6_all_k1000_m1_g35_tmf_r1 fe6_all_k1000_m2_g35_tmf_r1 \
  fs:$D/v2_scope_cpu_r1.tsv:2 fs:$D/v2_scope_gput0_r1.tsv:2 fs:$D/v2_scope_diag_r3d_r1.tsv:2 fs:$D/v2_scope_diag_r1.tsv:2 > $O/headline_v2.log 2>&1 || echo "headline failed" >> $O/notes.txt
ls -l $D/scope40.* > $O/db_files_scope.txt
$P $W/phase1/v2_summary.py > $O/v2_summary.log 2>&1 || echo "v2_summary failed" >> $O/notes.txt
for r in 2 3; do
  rec v2_scope_cpu_r$r $D/v2_scope_cpu_r$r.tsv $Z search $S $S --threads $TH --topk 1000 --max-out 1000 -o $D/v2_scope_cpu_r$r.tsv --timing-json $O/rec/v2_scope_cpu_r$r.timing.json
  rec v2_scope_gput0_r$r $D/v2_scope_gput0_r$r.tsv $Z search $S $S $GPU_FLAGS --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_scope_gput0_r$r.tsv --timing-json $O/rec/v2_scope_gput0_r$r.timing.json
  rec v2_scope_diag_r3d_r$r $D/v2_scope_diag_r3d_r$r.tsv $Z search $S $S $GPU_FLAGS $DI --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_scope_diag_r3d_r$r.tsv --timing-json $O/rec/v2_scope_diag_r3d_r$r.timing.json
  rec v2_scope_diag_r$r $D/v2_scope_diag_r$r.tsv $Z search $S $S $GPU_FLAGS $DI --rescore3d off --topk 1000 --max-out 1000 -o $D/v2_scope_diag_r$r.tsv --timing-json $O/rec/v2_scope_diag_r$r.timing.json
  [ $r -gt 1 ] && rm -f "${D:?}"/v2_scope_*_r$r.tsv
done
$P $W/phase1/v2_summary.py > $O/v2_summary.log 2>&1 || echo "v2_summary failed" >> $O/notes.txt
date -u +%FT%TZ > $O/SCOPE_DONE; exit 0
