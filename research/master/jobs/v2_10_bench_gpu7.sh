# TIMEOUT: 64800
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
# ---------------- SCOPe40: all 11,211 queries vs 11,211 ----------------
S=$D/scope40; DI="--stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $S.diag_d256_b1.diagidx"
for r in 1 2 3; do
  rec v2_scope_cpu_r$r $D/v2_scope_cpu_r$r.tsv $Z search $S $S --threads $TH --topk 1000 --max-out 1000 -o $D/v2_scope_cpu_r$r.tsv --timing-json $O/rec/v2_scope_cpu_r$r.timing.json
  rec v2_scope_gput0_r$r $D/v2_scope_gput0_r$r.tsv $Z search $S $S $GPU_FLAGS --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_scope_gput0_r$r.tsv --timing-json $O/rec/v2_scope_gput0_r$r.timing.json
  rec v2_scope_diag_r3d_r$r $D/v2_scope_diag_r3d_r$r.tsv $Z search $S $S $GPU_FLAGS $DI --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_scope_diag_r3d_r$r.tsv --timing-json $O/rec/v2_scope_diag_r3d_r$r.timing.json
  rec v2_scope_diag_r$r $D/v2_scope_diag_r$r.tsv $Z search $S $S $GPU_FLAGS $DI --rescore3d off --topk 1000 --max-out 1000 -o $D/v2_scope_diag_r$r.tsv --timing-json $O/rec/v2_scope_diag_r$r.timing.json
  [ $r -gt 1 ] && rm -f "${D:?}"/v2_scope_*_r$r.tsv
done
# ---------------- CATH S40 ----------------
C=$D/cath40
if [ ! -s $C.diag_d256_b1.diagidx ]; then
  mkdir -p $D/cath_pdb; for f in $HC/raw/s40pdb/dompdb/*; do ln -sf $f $D/cath_pdb/$(basename $f).pdb; done
  /usr/bin/time -v $Z createdb $D/cath_pdb -o $C --workers $TH > $O/createdb_cath.log 2>&1 || exit 1
  $Z diag-index $C --diag-d 256 --diag-bits 1 > $O/diagidx_cath.log 2>&1 || exit 1
fi
if [ ! -s $D/cathq1000.meta ]; then mkdir -p $D/cathq1000; while read f; do ln -sf $HC/raw/s40pdb/dompdb/$f $D/cathq1000/$f.pdb; done < $HC/queries_q1000.txt
  $Z createdb $D/cathq1000 -o $D/cathq1000 --workers $TH > $O/createdb_cathq.log 2>&1 || exit 1; fi
CD="--stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $C.diag_d256_b1.diagidx"
rec v2_cath_all_cpu $D/v2_cath_all_cpu.tsv $Z search $C $C --threads $TH --topk 1000 --max-out 1000 -o $D/v2_cath_all_cpu.tsv --timing-json $O/rec/v2_cath_all_cpu.timing.json
rec v2_cath_all_diag_r3d $D/v2_cath_all_diag_r3d.tsv $Z search $C $C $GPU_FLAGS $CD --rescore3d on --topk 1000 --max-out 1000 -o $D/v2_cath_all_diag_r3d.tsv --timing-json $O/rec/v2_cath_all_diag_r3d.timing.json
rec v2_cath_all_diag $D/v2_cath_all_diag.tsv $Z search $C $C $GPU_FLAGS $CD --rescore3d off --topk 1000 --max-out 1000 -o $D/v2_cath_all_diag.tsv --timing-json $O/rec/v2_cath_all_diag.timing.json
for r in 1 2 3; do
  rec v2_cath_q1000_cpu_r$r - $Z search $D/cathq1000 $C --threads $TH --topk 1000 --max-out 1000 -o $D/tmp_q.tsv --timing-json $O/rec/v2_cath_q1000_cpu_r$r.timing.json
  rec v2_cath_q1000_diag_r3d_r$r - $Z search $D/cathq1000 $C $GPU_FLAGS $CD --rescore3d on --topk 1000 --max-out 1000 -o $D/tmp_q.tsv --timing-json $O/rec/v2_cath_q1000_diag_r3d_r$r.timing.json
done; rm -f "${D:?}/tmp_q.tsv"
# other rows on all CATH queries (same flags as the q1000 rows of SUMMARY.md / e1 / p7_cath_tool)
FL="--topk 1000 --max-out 1000 --cos-scale 55.0 --cos-shift -20.0 --gap-open 21.0 --gap-extend 2.1 --csls 0.0 --aa-weight 1.4 --rev --comp-bias --rescore3d"
E=$W/bin_fe/zerop_fe_gpu_v6; X=/dev/shm/zerop_master/p2; WC=/dev/shm/zerop_master/p2w_cath; QA=$HC/data/domains.txt
[ -s /dev/shm/zerop_master/e1/cath_rt_w0.0_k50.f32 ] || $P $W/phase2/make_cath_inputs.py /dev/shm/zerop_master/e1 0
rec cath_all_up_v1 $D/cath_all_up_v1.tsv $W/upstream/bin/sw_fast_0p_gpu search $QA $HC/data/db/cath40 $D/cath_all_up_v1.tsv $FL --timing-json $O/rec/cath_all_up_v1.timing.json
rec cath_all_m1 $D/cath_all_m1.tsv $E search $QA $HC/data/db/cath40 $D/cath_all_m1.tsv $FL --timing-json $O/rec/cath_all_m1.timing.json --s1-bias /dev/shm/zerop_master/e1/cath_rt_w0.0_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1
rec cath_all_m2 $D/cath_all_m2.tsv $E search $QA $HC/data/db/cath40 $D/cath_all_m2.tsv $FL --timing-json $O/rec/cath_all_m2.timing.json --s1-extra $X/cath_s1x_w0.5.t.f16 $X/cath_s1x_w0.5.q.f16 --s1-bias $X/cath_rt_w0.5_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1
rec cath_all_m2w $D/cath_all_m2w.tsv $E search $QA $WC/cath40 $D/cath_all_m2w.tsv $FL --timing-json $O/rec/cath_all_m2w.timing.json --s1-extra $WC/x.t.f16 $WC/x.q.f16 --s1-extra-dim 256 --s1-bias $WC/rt_k50.f32 --s1-bias-w 0.5 --gate-thresh 35 --tm-fast1
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; FD=$D/fsg; mkdir -p $FD
[ -s $FD/cath_pad.done ] || { $FG makepaddedseqdb $HC/data/fsdb/cath40 $FD/cath_pad --threads 16 > $FD/pad.log 2>&1 && echo ok > $FD/cath_pad.done; }
for cfg in default maxall_einf; do t=cath_all_fsgpu_$cfg; A=""; [ $cfg = maxall_einf ] && A="--max-seqs 30744 -e inf"
  [ -s $D/$t.tsv ] && continue
  # queries in chunks of 3,000 (max-seqs all writes ~23k hits per query); keep each query's top 1,000 by bits
  cut -f1 $HC/data/fsdb/cath40.index | split -l 3000 - $FD/qchunk_; t0=$(date +%s.%N); : > $D/$t.tsv.tmp
  for c in $FD/qchunk_*; do b=$(basename $c)
    for s in "" _ss _ca _h; do $FG createsubdb $c $HC/data/fsdb/cath40$s $FD/$b$s -v 1; done
    rm -rf "${FD:?}/aln_$t"* "${FD:?}/tmp_$t"
    $FG search $FD/$b $FD/cath_pad $FD/aln_$t $FD/tmp_$t --threads 16 -a --gpu 1 $A >> $O/rec/$t.log 2>&1 || { echo "$t failed on $b" >> $O/notes.txt; break; }
    $FG convertalis $FD/$b $FD/cath_pad $FD/aln_$t $FD/$b.tsv --format-output query,target,bits,evalue --threads 16 -v 1
    sort -t$'\t' -k1,1 -k3,3gr -S 8G $FD/$b.tsv | awk -F'\t' '$1!=q{q=$1;n=0} n++<1000' >> $D/$t.tsv.tmp
    rm -rf "${FD:?}/$b" "${FD:?}/$b".* "${FD:?}/${b}"_* "${FD:?}/aln_$t"* "${FD:?}/tmp_$t"
  done
  t1=$(date +%s.%N); mv $D/$t.tsv.tmp $D/$t.tsv
  echo "{\"tag\": \"$t\", \"wall_s\": $(echo "$t1 - $t0" | bc), \"note\": \"30,744 queries in 3,000-query chunks, foldseek-gpu --gpu 1 -a, no gpuserver; top 1,000 per query kept\"}" > $O/rec/$t.json
  rm -f "${FD:?}"/qchunk_*
done
# ---------------- evaluation ----------------
R=/dev/shm/zerop_master/runs; FS=/dev/shm/zerop_master/fs_scope
$P $W/phase1/v2_upstream_eval.py $O/upstream_scope.json scope v2_cpu=$D/v2_scope_cpu_r1.tsv v2_gpu_tier0=$D/v2_scope_gput0_r1.tsv \
  v2_gpu_diag_r3d=$D/v2_scope_diag_r3d_r1.tsv v2_gpu_diag=$D/v2_scope_diag_r1.tsv 0p_v1=$R/up_gpu_all_k1000_r3d1_aa1.4_1.tsv \
  M1=$R/fe6_all_k1000_m1_g35_tmf_r1.tsv M2=$R/fe6_all_k1000_m2_g35_tmf_r1.tsv M2w=$R/fe6_all_k1000_m2w_g35_tmf_r1.tsv \
  fsgpu_default=$FS/fsgpu_default_scope.tsv fsgpu_maxall_einf=$FS/fsgpu_maxall_einf_scope.tsv fs_exh_3diaa=$FS/fs_exh_aa.tsv.zst \
  --ref v2_cpu --ref 0p_v1 > $O/upstream_scope.log 2>&1 || echo "upstream scope eval failed" >> $O/notes.txt
$P $W/phase1/v2_upstream_eval.py $O/upstream_cath.json cath v2_cpu=$D/v2_cath_all_cpu.tsv v2_gpu_diag_r3d=$D/v2_cath_all_diag_r3d.tsv \
  v2_gpu_diag=$D/v2_cath_all_diag.tsv 0p_v1=$D/cath_all_up_v1.tsv M1=$D/cath_all_m1.tsv M2=$D/cath_all_m2.tsv M2w=$D/cath_all_m2w.tsv \
  fsgpu_default=$D/cath_all_fsgpu_default.tsv fsgpu_maxall_einf=$D/cath_all_fsgpu_maxall_einf.tsv \
  --ref v2_cpu --ref 0p_v1 > $O/upstream_cath.log 2>&1 || echo "upstream cath eval failed" >> $O/notes.txt
# our protocol: SCOPe TEST (headline.py, same CIs as SUMMARY.md) and CATH q1000 (h_cath zeval)
$P $W/bin/headline.py $O/headline_v2 up_gpu_all_k1000_r3d1_aa1.4_1 fs:$FS/fsgpu_default_scope.tsv:2 -- fe6_all_k1000_m1_g35_tmf_r1 fe6_all_k1000_m2_g35_tmf_r1 \
  fs:$D/v2_scope_cpu_r1.tsv:2 fs:$D/v2_scope_gput0_r1.tsv:2 fs:$D/v2_scope_diag_r3d_r1.tsv:2 fs:$D/v2_scope_diag_r1.tsv:2 > $O/headline_v2.log 2>&1 || echo "headline failed" >> $O/notes.txt
for t in v2_cath_all_cpu v2_cath_all_diag_r3d v2_cath_all_diag; do
  [ -s $O/zeval_$t.json ] || $P -I $HC/scripts/zeval.py $D/$t.tsv --json $O/zeval_$t.json --ref $RC/gpu_top1000_r3d_aa14.tsv --ref $RC/fsgpu_default_cath.tsv > $O/zeval_$t.log 2>&1
done
# sizes of every v2 DB file (B/res)
ls -l $D/scope40.* $D/cath40.* > $O/db_files.txt
date -u +%FT%TZ > $O/BENCH_DONE; exit 0
