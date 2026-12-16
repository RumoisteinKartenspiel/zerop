# TIMEOUT: 43200
# S4 (owner 2026-12-16, scalability): remove the middle-stage jump between 0.5 M and 5 M. The current path expands the
# union of all 300 queries' top-10k candidates (~3 M entries, ~60 GB) to disk and streams it to the GPU. Two variants,
# middle 10k (3D on 1k) at 5 M and 7.5 M, engine v10, same candidates and settings as phase8/eng_scale_gpu6:
#  (a) host-RAM: the same expanded DB on the RAM disk (/dev/shm = page-locked-like host memory, no disk reads);
#  (b) GPU-resident batches: queries in batches of 30; per batch only its candidates are expanded (GPU decode) into a DB
#      that fits the GPU; engine time + expansion time per batch, summed per query.
# Reference: streaming timings in phase8/eng_scale_gpu6/middle10k_*_v10g8_r*. Outputs e_review/scale/s4_*.
# (Engine changes for an in-engine resident store were judged larger than a few hours; not attempted.)
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
STOCK="--cos-scale 55 --cos-shift -20 --gap-open 21 --gap-extend 2.1 --csls 0 --aa-weight 1.4 --rev --comp-bias"; SDB=/home/noahh/frontier_testbed/data/prep/db/scope40
ENG=$W/bin_fe/zerop_fe_gpu_v10
for SZ in 5000000 all; do sfx=$(sfx_of $SZ); V=dump50k.sum0.5-wccn0.1+csls@$SZ; E=/dev/shm/zerop_master/s4_$sfx; mkdir -p $E
  [ -s contam/$V.npz ] || { echo "missing $V"; continue; }
  [ -s $E/c.done ] || { $P $W/phase8/e2e_cands.py $V 10000 $E/c > $E/c.log 2>&1 && echo ok > $E/c.done; } || exit 1
  # (b) GPU-resident batches
  [ -s $E/batches.done ] || { $P s4_batches.py $E/c 30 $E/b > $E/batches.log 2>&1 && echo ok > $E/batches.done; } || exit 1
  for B in $E/b/b*; do i=$(basename $B); o=$O/s4_${sfx}_resident_$i.json; [ -s $o ] && continue
    t0=$(date +%s.%N)
    ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $B/ids.txt $B/afdb --gpu > $B/expand.log 2>&1 || exit 1
    te=$(echo "$(date +%s.%N) - $t0" | bc); nq=$(cut -f1 $B/afdb.cands $B/scope.cands | sort -u | wc -l)
    for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$B/afdb
      $ENG search $QDB $db $B/out_$part.tsv --cands-tsv $B/$part.cands --topk 10000 --max-out 1000 --no-exclude-self --rescore3d --tm-fast1 --rescore-topn 1000 $STOCK --bound-scan-max-res 0 --gather-threads 8 --timing-json $B/$part.timing.json > $B/$part.log 2>&1 || exit 1
    done
    $P - $B $o $te $nq <<'PY' || exit 1
import json, sys, os
B, o, te, nq = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
t = {p: json.load(open(f"{B}/{p}.timing.json")) for p in ("scope", "afdb")}
r = {"batch": os.path.basename(B), "n_queries": nq, "expand_s": te, "expanded_bytes": sum(os.path.getsize(os.path.join(B, f)) for f in os.listdir(B) if f.startswith("afdb.")),
     "engine_s": sum(v.get("internal_total_s", 0) for v in t.values()), "db_load_s": sum(v.get("db_load_s", 0) for v in t.values()),
     "residency_mode": t["afdb"].get("residency_mode"), "peak_device_bytes": t["afdb"].get("peak_device_bytes"), "timing": t}
r["engine_ms_per_query"] = 1000 * r["engine_s"] / nq; r["expand_ms_per_query"] = 1000 * te / nq
json.dump(r, open(o + ".tmp", "w"), indent=1); os.replace(o + ".tmp", o)
PY
    rm -rf $B/afdb*
  done
  # (a) host-RAM variant: all candidates of the 300 queries expanded once into /dev/shm, streamed by the engine
  o=$O/s4_${sfx}_ramdisk_r1_afdb.timing.json
  if [ ! -s $O/s4_${sfx}_ramdisk_r2_afdb.timing.json ]; then
    X=$E/all; mkdir -p $X
    [ -s $X/ids.txt ] || cat $E/b/b*/ids.txt | sort -n -u > $X/ids.txt
    [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || exit 1
    for r in 1 2; do for part in scope afdb; do db=$SDB; [ $part = afdb ] && db=$X/afdb
      [ -s $O/s4_${sfx}_ramdisk_r${r}_$part.timing.json ] || $ENG search $QDB $db $E/ram_$part.tsv --cands-tsv $E/c_$part.cands --topk 10000 --max-out 1000 --no-exclude-self --rescore3d --tm-fast1 --rescore-topn 1000 $STOCK --bound-scan-max-res 0 --gather-threads 8 --timing-json $O/s4_${sfx}_ramdisk_r${r}_$part.timing.json > $E/ram_$part.log 2>&1 || exit 1
    done; done
    rm -rf $X
  fi
done
$P s_summary.py > /dev/null 2>&1
date -u +%FT%TZ > $O/S4_DONE; exit 0
