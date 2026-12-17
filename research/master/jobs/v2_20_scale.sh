# TIMEOUT: 64800
# NOSTEAL
# zerop v2 scalability (owner 2026-12-17: scalability is the priority): v2 GPU diag Stage 1 on the nested AFDB subsets of
# S1 / phase 8 (rank by splitmix64(key ^ 20261215)), the same 300 TEST queries and 0p-TM >= 0.5 truth as the 0.5 / 5 / 7.5 M
# tables. Target DB per size: v2 0PDBv4 written by phase1/v2_afdb_db.py from the Foldseek afdb50 sample (byte-identical
# layout to v2 createdb, checked on SCOPe40; coordinates identical to our expand path), then v2's own `zerop compressca`
# (.ca_d16) and `zerop diag-index` (d256, 1 bit). No pLDDT in the Foldseek-derived sample: unweighted (upstream ships
# afdb_2m_unweighted for this case). Searches: --rescore3d on and off (upstream's AFDB recipe uses off), 3 repeats each.
# SCOPe40 part searched once per mode and merged by score (the scale DB = SCOPe40 + AFDB subset, as for all other rows).
# usage (queue): SIZES="500000 2000000 all" bash v2_20_scale.sh   (sizes from the job name's env line below)
source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh
SIZES=${SIZES:-"500000 1000000 2000000 5000000 all"}
v2_scope_db || exit 1; v2_q300_db || exit 1
SC=$D/scale; mkdir -p $SC $O/scale; B=$W/scratch/v2_afdb; mkdir -p $B
S=$D/scope40; SDI="--stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $S.diag_d256_b1.diagidx"
( flock 8
  rec scale_scope_diag_r3d $SC/scope_diag_r3d.tsv $Z search $D/q300db $S $GPU_FLAGS $SDI --rescore3d on --topk 1000 --max-out 1000 -o $SC/scope_diag_r3d.tsv --timing-json $O/rec/scale_scope_diag_r3d.timing.json
  rec scale_scope_diag $SC/scope_diag.tsv $Z search $D/q300db $S $GPU_FLAGS $SDI --rescore3d off --topk 1000 --max-out 1000 -o $SC/scope_diag.tsv --timing-json $O/rec/scale_scope_diag.timing.json
) 8> $SC/scope.lock
for N in $SIZES; do
  X=$B/afdb_$N
  if [ ! -s $O/scale/build_$N.json ]; then
    df -h / | tail -1 >> $O/scale/df.log
    avail=$(df --output=avail -B1G / | tail -1); [ "$avail" -gt 170 ] || { echo "scale $N skipped: only ${avail} GB free on /" >> $O/notes.txt; continue; }
    $P $W/phase1/v2_afdb_db.py $N $X > $O/scale/build_$N.log 2>&1 || { echo "scale build $N failed" >> $O/notes.txt; continue; }
    t0=$(date +%s.%N); $Z compressca $X --delete-ca >> $O/scale/build_$N.log 2>&1 || { echo "compressca $N failed" >> $O/notes.txt; continue; }; t1=$(date +%s.%N)
    rm -f "${X:?}.tier0_fp16"   # not used by diag search (results identical, checked at 20k); v2's afdb_2m ships none
    $Z diag-index $X --diag-d 256 --diag-bits 1 >> $O/scale/build_$N.log 2>&1 || { echo "diag-index $N failed" >> $O/notes.txt; continue; }; t2=$(date +%s.%N)
    $P -c "
import json,os; b=json.load(open('$X.build.json')); fs=['$X'+s for s in ('.meta','.aa','.ca_d16','.diag_d256_b1.diagidx')]
b.update(compressca_s=$t1-$t0, diagidx_s=$t2-$t1, files={os.path.basename(f): os.path.getsize(f) for f in fs}); b['bytes']=sum(b['files'].values())
json.dump(b, open('$O/scale/build_$N.json','w'), indent=1)" || continue
  fi
  [ -s $X.diag_d256_b1.diagidx ] || { echo "scale $N: DB gone but searches missing" >> $O/notes.txt; continue; }
  DI="--stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $X.diag_d256_b1.diagidx"
  for r in 1 2 3; do
    rec scale_${N}_diag_r3d_r$r $SC/afdb_diag_r3d_$N.r$r.tsv $Z search $D/q300db $X $GPU_FLAGS $DI --rescore3d on --topk 1000 --max-out 1000 -o $SC/afdb_diag_r3d_$N.r$r.tsv --timing-json $O/rec/scale_${N}_diag_r3d_r$r.timing.json
    rec scale_${N}_diag_r$r $SC/afdb_diag_$N.r$r.tsv $Z search $D/q300db $X $GPU_FLAGS $DI --rescore3d off --topk 1000 --max-out 1000 -o $SC/afdb_diag_$N.r$r.tsv --timing-json $O/rec/scale_${N}_diag_r$r.timing.json
  done
  for m in diag_r3d diag; do
    [ -s $SC/v2_${m}_$N.tsv ] || cat $SC/scope_$m.tsv $SC/afdb_${m}_$N.r1.tsv > $SC/v2_${m}_$N.tsv
    rm -f "${SC:?}/afdb_${m}_$N".r[23].tsv
  done
  rm -rf "${X:?}" "${X:?}".*
done
cd $W/phase1
for s in 05A 5M 75M; do
  $P e_paired.py $O/scale/paired_$s.json.new $s '^v2' fsgpu_default_500000,fsgpu_ms10k_500000,fsgpu_default_5000000,fs_gpu_default_all,fs_gpu_einf_all,fs_gpu_ms10k_all,fs_exhinf_all,p1f2:dump50k.sum0.5+csls@500000_K10000_swn_r3d3000,p1m5:dump50k.sum0.5+csls@5000000_K10000_swn_r3d3000,p1w75:dump50k.sum0.5+csls@all_K10000_swn_r3d3000 > $O/scale/paired_$s.log 2>&1 && mv $O/scale/paired_$s.json.new $O/scale/paired_$s.json
done
$P $W/phase1/v2_summary.py > $O/v2_summary.log 2>&1
date -u +%FT%TZ > $O/scale/DONE_$(echo $SIZES | tr ' ' _); exit 0
