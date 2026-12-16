# TIMEOUT: 14400
# Engine time at database scale (5 M or 7.5 M; SZ below): the engine stages after Stage 1 run on the candidates only, but at
# scale the DB does not fit the GPU, so the engine streams candidate blocks from host memory, and v7 fell back to the v1 SW
# kernel (no target bound when the DB has > 32 M residues). v8 adds --bound-scan-max-res 0 (host scan of the bound, counted
# in DB open). On one DB holding every AFDB entry in the GPU-prefilter union's lists at this size (expanded from the
# compact store; superset of the WCCN top 10k), for the same 300 TEST queries: default K1000, middle 10k (3D 1k / 3k),
# union 20k (3D 3k / 5k), candidates from the existing dumps (no prefilter in this job). v7 once (reference output),
# v8 twice (timed). Outputs must agree (checked). Borrowed A40, GPU recorded.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
SZ=5000000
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
for k in 1000 10000; do [ -s $E/c_$k.done ] || { $P $W/phase8/e2e_cands.py $V $k $E/c_$k && echo ok > $E/c_$k.done; } || exit 1; done
[ -s $E/cu.done ] || { $P $W/phase8/e2e_cands.py $U 20000 $E/cu && echo ok > $E/cu.done; } || exit 1
for x in default:c_1000:1000:1000 middle10k:c_10000:10000:1000 middle10k_w3k:c_10000:10000:3000 union_gp20k_w3k:cu:20000:3000 union_gp20k_w5k:cu:20000:5000; do
  IFS=: read nm c k N <<< "$x"
  for run in v7:1 v8:1 v8:2; do b=${run%:*}; r=${run#*:}; t=${nm}_${SZ}_${b}_r$r; [ -s $O/${t}_afdb.timing.json ] && continue
    extra=""; [ $b = v8 ] && extra="--bound-scan-max-res 0"
    for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$XA/afdb
      $W/bin_fe/zerop_fe_gpu_$b search $QDB $db $E/${t}_$part.tsv --cands-tsv $E/${c}_$part.cands --topk $k --max-out 1000 --no-exclude-self --rescore3d --tm-fast1 --rescore-topn $N $STOCK $extra --timing-json $O/${t}_$part.timing.json.tmp > $E/$t.$part.log 2>&1 || exit 1
      mv $O/${t}_$part.timing.json.tmp $O/${t}_$part.timing.json
    done
  done
  # agreement v7 vs v8 (r1): same targets in the final lists, scores within int16/int8 tolerance
  $P - $E/${nm}_${SZ}_v7_r1_afdb.tsv $E/${nm}_${SZ}_v8_r1_afdb.tsv > $O/${nm}_${SZ}_agree.txt <<'PY'
import sys
def rd(f): return {(l.split("\t")[0], l.split("\t")[1]): float(l.split("\t")[2]) for l in open(f)}
a, b = rd(sys.argv[1]), rd(sys.argv[2]); com = set(a) & set(b)
print("pairs v7 %d v8 %d common %d (%.4f), max |score diff| %.3f" % (len(a), len(b), len(com), len(com) / max(1, len(a)), max([abs(a[k] - b[k]) for k in com] or [0])))
PY
  [ "$SZ" = 5000000 ] && for part in scope afdb; do cp $E/${nm}_${SZ}_v8_r1_$part.tsv /dev/shm/zerop_master/p1u5/es8_$nm@${SZ}_K0_swn_$part.r3d.tsv; done
  rm -f $E/${nm}_${SZ}_v*_r2_*.tsv
done
rm -rf $E $XA
exit 0
