# Shared helpers for the zerop v2 comparison jobs (sourced). Upstream zerop v2 = github.com/ronboger/zerop b369db8,
# built MIT-only (-DZEROP_WITH_TMALIGN=OFF -DZEROP_WITH_CUDA=ON, sm_86) in ~/zerop_v2 (see ~/zerop_v2/PROVENANCE_frontier.md).
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-6,7}   # the queue lane pins one GPU (6 or 7); never others
case "$CUDA_VISIBLE_DEVICES" in 6|7|6,7) ;; *) echo "refusing CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; exit 1;; esac
# owner 2026-12-17: CPU steps may use up to 50 threads when cores are free, at the lowest priority (whole job nice 19, idle I/O)
renice -n 19 -p $$ > /dev/null 2>&1; ionice -c3 -p $$ > /dev/null 2>&1
TH=$(awk -v l="$(cut -d' ' -f1 /proc/loadavg)" -v n="$(nproc)" 'BEGIN{t=int(n-l-16); if(t>50)t=50; if(t<8)t=8; print t}')
export CUDA_PATH=/usr TMPDIR=/dev/shm/zerop_master/tmp OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH MKL_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH
mkdir -p $TMPDIR
W=/home/noahh/frontier_testbed/zerop_master; V2=/home/noahh/zerop_v2; Z=$V2/.venv/bin/zerop; P=/home/noahh/frontier_testbed/env/bin/python
D=/dev/shm/zerop_master/v2; O=${V2_OUT:-$W/e_review/v2}; HC=$W/h_cath; RC=/dev/shm/zerop_master/h_cath/runs
mkdir -p $D $O $O/rec
GPU_FLAGS="--gpu 0"
# rec TAG OUT_TSV|- CMD...: run once, record wall (s), peak host RSS, peak device memory of this GPU, load, other GPU
# processes at start; the engine timing JSON (if the command writes $O/rec/TAG.timing.json) sits next to it.
rec() {
  local tag=$1 out=$2; shift 2
  [ -s $O/rec/$tag.json ] && { echo "skip $tag"; return 0; }
  local oth; oth=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  local l0; l0=$(cut -d' ' -f1 /proc/loadavg)
  nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $O/rec/$tag.gpumem 2>/dev/null & local SM=$!
  local t0; t0=$(date +%s.%N)
  /usr/bin/time -v -o $O/rec/$tag.time "$@" > $O/rec/$tag.log 2>&1; local rc=$?
  local t1; t1=$(date +%s.%N); kill $SM 2>/dev/null; wait $SM 2>/dev/null
  local rss; rss=$(grep -o 'Maximum resident set size (kbytes): [0-9]*' $O/rec/$tag.time | grep -o '[0-9]*$')
  local gm; gm=$(sort -n $O/rec/$tag.gpumem | tail -1); local gb; gb=$(sort -n $O/rec/$tag.gpumem | head -1)
  local nl=0; [ "$out" != - ] && [ -s "$out" ] && nl=$(wc -l < "$out")
  [ $rc -eq 0 ] || { echo "$tag failed rc=$rc (see rec/$tag.log)" >> $O/notes.txt; return 1; }
  cat > $O/rec/$tag.json <<EOF
{"tag": "$tag", "cmd": "$(echo "$*" | sed 's/"/\\"/g')", "wall_s": $(echo "$t1 - $t0" | bc), "max_rss_kb": ${rss:-0},
 "gpu_mem_peak_mib": ${gm:-0}, "gpu_mem_base_mib": ${gb:-0}, "out_lines": $nl, "load_start": $l0, "other_gpu_procs_start": $oth,
 "cuda_visible": "$CUDA_VISIBLE_DEVICES", "date": "$(date -u +%FT%TZ)", "zerop_v2_commit": "$(git -C $V2 rev-parse --short HEAD)"}
EOF
}
# scope40 / query DBs with v2's own createdb (structures = our SCOPe40 PDB files, symlinked with a .pdb suffix)
v2_scope_db() {
  [ -s $D/scope40.diag_d256_b1.diagidx ] && return 0
  exec 9> $D/scope_build.lock; flock 9
  [ -s $D/scope40.diag_d256_b1.diagidx ] && { flock -u 9; return 0; }
  mkdir -p $D/scope_pdb; for f in /home/noahh/frontier_testbed/data/scop/pdb/*; do ln -sf $f $D/scope_pdb/$(basename $f).pdb; done
  $Z createdb $D/scope_pdb -o $D/scope40 --workers $TH > $O/createdb_scope.log 2>&1 || return 1
  $Z diag-index $D/scope40 --diag-d 256 --diag-bits 1 > $O/diagidx_scope.log 2>&1 || return 1
  flock -u 9
}
v2_q300_db() {   # the 300 phase-1c TEST queries of the AFDB scale tables
  [ -s $D/q300db.meta ] && return 0
  $P -c "
import sys,numpy as np; sys.path.insert(0,'$W/phase1'); import vecs as V
n=V.scope_names(); q=[n[i] for i in np.load('$W/phase1/contam/dump.t0@500000.npz')['qsel']]
open('$D/q300.txt','w').write('\n'.join(q)+'\n')" || return 1
  mkdir -p $D/q300; while read f; do ln -sf /home/noahh/frontier_testbed/data/scop/pdb/$f $D/q300/$f.pdb; done < $D/q300.txt
  $Z createdb $D/q300 -o $D/q300db --workers $TH > $O/createdb_q300.log 2>&1
}
