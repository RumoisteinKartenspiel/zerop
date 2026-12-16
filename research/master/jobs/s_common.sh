# shared helpers for the scalability jobs S1-S4 (owner 2026-12-16); sourced by s1_*.sh / s2_*.sh / s4_*.sh
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export CUDA_PATH=/usr OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp MID_VARIANTS=swn
W=/home/noahh/frontier_testbed/zerop_master; D=/home/noahh/frontier_testbed/data/afdb50_sample; T=/home/noahh/frontier_testbed/exp/gpu/compact/tables
QDB=/dev/shm/zerop_master/p1c/dump.t0@500000_q; O=$W/e_review/scale; mkdir -p $O
sfx_of() { case $1 in all) echo 75M;; 500000) echo 05M;; 1000000) echo 1M;; 2000000) echo 2M;; 5000000) echo 5M;; *) echo $1;; esac; }
safe() { echo "$1" | tr -c "a-zA-Z0-9.+\n" _; }
# mid_run METHOD SIZE "R3D_LIST": expand the union of the 300 queries' top-10k candidates from the compact store (disk scratch,
# one expansion at a time), run middle2 (SW over 10k, 3D on the top R3D by SW/sqrt(min L)) for each R3D, keep JSON +
# /usr/bin/time -v (host RSS) per run, delete the expansion. At 0.5 M the fully expanded 0.5 M DB is used.
mid_run() {
  local m=$1 n=$2 r3l=$3 sfx; sfx=$(sfx_of $n); local md=/dev/shm/zerop_master/s1_$sfx need=0
  for r in $r3l; do [ -s $O/middle2_${sfx}_$(safe "$m")_r3d$r.json ] || need=1; done; [ $need = 0 ] && return 0
  [ -s "contam/dump50k.$m@$n.npz" ] || { echo "missing dump $m@$n"; return 1; }
  local X ADB
  if [ $n = 500000 ]; then bash $W/jobs/p8s_build.sh || return 1; ADB=/dev/shm/zerop_master/p8s_500000/afdb; X=""
  else
    X=$W/scratch/s1_${sfx}_$(safe "$m"); mkdir -p $X; ADB=$X/afdb
    while [ $(du -s --block-size=1G $W | cut -f1) -gt 90 ] && [ ! -s $X/afdb.meta ]; do sleep 60; done
    [ -s $X/ids.txt ] || { $P -c "
import numpy as np
t = np.load('contam/dump50k.$m@$n.npz')['top'][:, :10000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt.tmp', u, fmt='%d'); print(len(u))
" > $X/ids.log && mv $X/ids.txt.tmp $X/ids.txt; } || return 1
    local t0=$(date +%s.%N)
    [ -s $X/afdb.meta ] || ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || return 1
    echo "{\"method\": \"$m\", \"size\": \"$n\", \"n_entries\": $(wc -l < $X/ids.txt), \"expand_s\": $(echo "$(date +%s.%N) - $t0" | bc), \"expanded_bytes\": $(du -sb $X | cut -f1)}" > $O/expand_${sfx}_$(safe "$m").json
  fi
  for r in $r3l; do local o=$O/middle2_${sfx}_$(safe "$m")_r3d$r.json; [ -s $o ] && continue
    MIDDLE_DIR=$md MID_R3D_N=$r /usr/bin/time -v -o $o.time.txt $P middle2.py "dump50k.$m@$n" 10000 $ADB $QDB $o > $o.log 2>&1 || return 1
    cp $md/dump50k.$m@${n}_K10000_*.timing.json $O/ 2>/dev/null
  done
  [ -n "$X" ] && rm -rf $X; rm -f $md/dump50k.$m@${n}_*.cands; return 0
}
