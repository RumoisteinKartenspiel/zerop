#!/bin/bash
# TIMEOUT: 36000
# NOSTEAL
# LZ (owner 2026-12-17, "queue both"): the lossy Calpha store at full 7.5 M scale. (1) encode all 7,503,768 AFDB entries with
# the h_codec closed-loop codec (model v1_d0.45_afdb, beam 8, kappa 0.2 = the SCOPe "lossy 0.45 A" row) in 8 shards
# (id % 8), measure B/res of the whole store (zcd + zci + znm, aa included) and encode/decode throughput; (2) decode, gather the
# union of the 300 TEST queries' K = 3,000 code shortlists (same 32 B dump as the lossless e2e K3000 rows), featurize the
# lossy coordinates (zerop_compact_v2 feat-set --gpu + createdb), run the middle stage (SW on 3k, 3D on 1k / 3k) into
# MIDDLE_DIR lz_75M; (3) P@100 / P@1000 under the 0p-TM truth against Foldseek-GPU and zerop v2 (e_paired) and under the
# TM-align truth (e_tm pooled); rebuild the paper table. Same queries, lists and engine as the lossless K3000 rows, so the
# lossy-vs-lossless difference is the coordinate codec only.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh
export CUDA_VISIBLE_DEVICES=6
L=$(cut -d' ' -f1 /proc/loadavg); TH=$(python3 -c "print(min(50,max(8,int(192-$L-16))))"); export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH
H=$W/h_codec; Z=$H/bin/zcodec_v1; M=$H/models/v1_d0.45_afdb.zcm; FS=$D/fsdb/afdb50
S=/dev/shm/zerop_master/lz; O=$W/e_review/lz; mkdir -p $S $O; export TMPDIR=$S
m="2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004"; K=3000
# do not disturb the SP timing job (CPU-heavy encode): wait for it, up to 3 h
for i in $(seq 1 180); do [ -s $W/e_review/sp/SP_DONE ] && break; ls /home/noahh/frontier_testbed/queue/*/running 2>/dev/null | grep -q sp_10_speed || break; sleep 60; done
# (1) encode + decode per shard
for r in 0 1 2 3 4 5 6 7; do
  [ -s $S/dec$r.seg ] && [ -s $O/enc$r.json ] && continue
  [ -s $S/in$r.coords.bin ] || nice -n 19 $Z fs2coords $FS $S/in$r.coords.bin --mod 8 --rem $r > $O/fs2coords$r.log 2>&1 || { echo "fs2coords $r failed" >> $O/notes.txt; exit 1; }
  t0=$(date +%s.%N)
  nice -n 19 $Z encode $M $S/in$r.coords.bin $S/store$r --beam 8 --kappa 0.2 --threads $TH --report $O/enc$r.json > $O/enc$r.log 2>&1 || { echo "encode $r failed" >> $O/notes.txt; exit 1; }
  echo "{\"shard\": $r, \"threads\": $TH, \"encode_wall_s\": $(echo "$(date +%s.%N) - $t0" | bc)}" > $O/enc$r.wall.json
  rm -f $S/in$r.coords.bin
  nice -n 19 $Z decode $M $S/store$r $S/dec$r.coords.bin --threads $TH --seg-out $S/dec$r.seg > $O/dec$r.json 2> $O/dec$r.log || { echo "decode $r failed" >> $O/notes.txt; exit 1; }
done
$P - <<EOF > $O/store_size.json
import json, glob, os
tot = {"entries": 0, "residues": 0, "zcd": 0, "zci": 0, "znm": 0}
for r in range(8):
    j = json.load(open("$O/enc%d.json" % r)); tot["entries"] += j["entries"]; tot["residues"] += j["residues"]
    for k in ("zcd", "zci", "znm"): tot[k] += j[k + "_bytes"]
tot["B_per_res"] = (tot["zcd"] + tot["zci"] + tot["znm"]) / tot["residues"]
tot["model_bytes"] = os.path.getsize("$M")
tot["encode_wall_s"] = sum(json.load(open("$O/enc%d.wall.json" % r))["encode_wall_s"] for r in range(8))
tot["files_on_disk_bytes"] = sum(os.path.getsize(f) for f in glob.glob("$S/store[0-7]*"))
print(json.dumps(tot, indent=1))
EOF
# (2) union of the K = 3,000 shortlists from the lossy store -> stock DB
X=$S/u$K; mkdir -p $X
[ -s $X/u.seg ] || nice -n 19 $P lz_subset.py $S $K $X/u > $O/subset.log 2>&1 || { echo "subset failed" >> $O/notes.txt; exit 1; }
rm -f $S/dec[0-7].coords.bin $S/dec[0-7].seg
if [ ! -s $X/db.meta ]; then
  t0=$(date +%s.%N)
  ZC_NULL_TABLE=$T/null_moments.f64 nice -n 19 $W/bin_fe/zerop_compact_v2 feat-set $X/u.coords.bin $T/tier0_proj.f32 $X/raw --seg $X/u.seg --gpu > $O/featset.log 2>&1 || { echo "feat-set failed" >> $O/notes.txt; exit 1; }
  nice -n 19 /home/noahh/frontier_testbed/zerop/bin/sw_fast_0p_mmap createdb $X/raw.coords.bin $X/raw.feat.bin $X/raw.tier0.bin $X/db --dim 55 --tier0-dim 512 > $O/createdb.log 2>&1 || { echo "createdb failed" >> $O/notes.txt; exit 1; }
  echo "{\"entries\": $(head -c 4 $X/u.coords.bin | od -An -td4 | tr -d ' '), \"featset_createdb_s\": $(echo "$(date +%s.%N) - $t0" | bc)}" > $O/featset.json
  rm -f $X/raw.feat.bin $X/raw.coords.bin $X/raw.tier0.bin $X/u.coords.bin
fi
md=/dev/shm/zerop_master/lz_75M; mkdir -p $md
for r in 1000 3000; do o=$O/middle2_75M_lossy045_K${K}_r3d$r.json; [ -s $o ] && continue
  MIDDLE_DIR=$md MID_R3D_N=$r nice -n 19 $P middle2.py "dump50k.$m@all" $K $X/db $QDB $o > $o.log 2>&1 || echo "middle r3d$r failed" >> $O/notes.txt
  cp $md/dump50k.$m@all_K${K}_*.timing.json $O/ 2>/dev/null
done
# (3) truths, paired against Foldseek-GPU and zerop v2, and against the lossless K3000 lists
nice -n 19 $P e_paired.py $O/lz_paired_75M.json 75M 'itq256a\+csls>sum0\.5\+csls@0\.004@all_K3000' fs_gpu_default_all,fs_gpu_ms10k_all,fs_gpu_einf_all,v2_diag_r3d_all > $O/lz_paired_75M.txt 2>&1
[ $(date +%s) -lt $(( $(cat /home/noahh/frontier_testbed/queue/DEADLINE) - 10*3600 )) ] && { while pgrep -f "e_tm.py pooled" > /dev/null; do sleep 120; done; nice -n 19 $P e_tm.py pooled $W/e_review/e3/pooled_tm.json $TH > $O/lz_pooled_tm.log 2>&1; }
nice -n 19 $P paper_table.py > $O/paper_table.log 2>&1
date -u +%FT%TZ > $O/LZ_DONE; exit 0
