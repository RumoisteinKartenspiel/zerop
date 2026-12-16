# TIMEOUT: 14400
# (set 3 at 7.5 M: only the three curve pipelines, skipped after 05:35 UTC (borrowed lanes end 06:00); queued behind
# set 2 on the same lane because both use es_all)
# (set 3: engine v10 with --gather-threads 8 (multithreaded host gather), same pipelines as sets 1-2, 2 repeats; lists
# compared with v8 set 1/2 outputs via the truth tables)
# (set 2: fast K500, sensitive K2000 -> 3D on 1000, and the smaller union WCCN 5k + GPU prefilter 10k (chosen on set A,
# p1u_budget3d) with 3D on 5k; v8 only, 2 repeats; r1 lists kept for the truth tables)
# Engine time at database scale (5 M or 7.5 M; SZ below): the engine stages after Stage 1 run on the candidates only, but at
# scale the DB does not fit the GPU, so the engine streams candidate blocks from host memory, and v7 fell back to the v1 SW
# kernel (no target bound when the DB has > 32 M residues). v8 adds --bound-scan-max-res 0 (host scan of the bound, counted
# in DB open). On one DB holding every AFDB entry in the GPU-prefilter union's lists at this size (expanded from the
# compact store; superset of the WCCN top 10k), for the same 300 TEST queries: default K1000, middle 10k (3D 1k / 3k),
# union 20k (3D 3k / 5k), candidates from the existing dumps (no prefilter in this job). v7 once (reference output),
# v8 twice (timed). Outputs must agree (checked). Borrowed A40, GPU recorded.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
SZ=all
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q
O=$W/phase8/eng_scale; E=/dev/shm/zerop_master/es_$SZ; mkdir -p $O $E; SDB=/home/noahh/frontier_testbed/data/prep/db/scope40
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias"
nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > $O/gpu_$SZ.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu_$SZ.csv
U=dump50k.u20_wccn10k_gp10k@$SZ; V=dump50k.sum0.5-wccn0.1+csls@$SZ; XA=$W/scratch/es_$SZ; mkdir -p $XA
if [ ! -s $XA/afdb.meta ]; then
  while [ $(du -s --block-size=1G $W | cut -f1) -gt 75 ]; do sleep 60; done
  $P -c "
import numpy as np
t = np.load('contam/$U.npz')['top']; u = np.unique(t[t >= 0]); np.savetxt('$XA/ids.txt', u, fmt='%d'); print(len(u))" > $XA/ids.log || exit 1
  while pgrep -u $(id -u) -f "zerop_compact_v1 expand" > /dev/null; do sleep 30; done   # one expansion at a time (~200 GB RAM each; OOM kills at 02:45 / 02:49)
  ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $XA/ids.txt $XA/afdb --gpu > $XA/expand.log 2>&1 || exit 1
fi
U15=dump50k.u15_wccn5k_gp10k@$SZ
[ -s contam/$U15.npz ] || $P make_union_dump.py $U15 15000 $V vec:$V:5000 tsv:/dev/shm/zerop_master/fs_fixed/gpref20k_$SZ.tsv:10000 > /dev/null || exit 1
for k in 500 1000 2000 10000; do [ -s $E/c_$k.done ] || { $P $W/phase8/e2e_cands.py $V $k $E/c_$k && echo ok > $E/c_$k.done; } || exit 1; done
[ -s $E/cu.done ] || { $P $W/phase8/e2e_cands.py $U 20000 $E/cu && echo ok > $E/cu.done; } || exit 1
[ -s $E/cu15.done ] || { $P $W/phase8/e2e_cands.py $U15 15000 $E/cu15 && echo ok > $E/cu15.done; } || exit 1
late() { [ $(date -u +%H%M) -ge 0535 ] && [ $(date -u +%H%M) -lt 0700 ]; }
for x in union_gp20k_w5k:cu:20000:5000 middle10k:c_10000:10000:1000 default:c_1000:1000:1000; do
  IFS=: read nm c k N <<< "$x"; late && { echo "too late for the borrowed lane"; break; }
  for r in 1 2; do t=${nm}_${SZ}_v10g8_r$r; [ -s $O/${t}_afdb.timing.json ] && continue
    for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$XA/afdb
      $W/bin_fe/zerop_fe_gpu_v10 search $QDB $db $E/${t}_$part.tsv --cands-tsv $E/${c}_$part.cands --topk $k --max-out 1000 --no-exclude-self --rescore3d --tm-fast1 --rescore-topn $N $STOCK --bound-scan-max-res 0 --gather-threads 8 --timing-json $O/${t}_$part.timing.json.tmp > $E/$t.$part.log 2>&1 || exit 1
      mv $O/${t}_$part.timing.json.tmp $O/${t}_$part.timing.json
    done
  done
  rm -f $E/${nm}_${SZ}_v10g8_r*_*.tsv
done
rm -rf $E $XA
exit 0
