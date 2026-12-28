#!/bin/bash
# TIMEOUT: 86400
# NOSTEAL
# NM-E3 (review 2026-12-18): held-out query set B at 7.5 M (see phase1/holdB75_eval.py). Ours (lossless store, K 3,000, 3D on
# 1k; headline and PCA-rerank Stage 1), Foldseek-GPU (3 operating points, padded 7.5 M DB of zr_e5 or rebuilt), zerop v2 (7.5 M
# DB rebuilt, ~10 min, deleted afterwards). Runs after zr_e2 / zr_e5 on the same GPU-6 lane.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh
export CUDA_VISIBLE_DEVICES=7; O=$W/e_review/nm/e3; MD=/dev/shm/zerop_master/hb75; HB=/dev/shm/zerop_master/p1hb; mkdir -p $O $MD/fs $MD/v2
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale
gpu_wait_free 7 2880 >> $O/gpu.log || exit 1
[ -s $HB/qB.meta ] && [ -s $HB/fq.dbtype ] || { echo "hold-out B query DBs missing in $HB" >> $O/notes.txt; exit 1; }
for m in "2lvl:sum0.5-itq256a+csls>sum0.5+csls@0.004" "2lvl:sum0.5-itq256a+csls>sum0.5-pca256i8+csls@0.004"; do
  [ -s "contam/dump50kB.$m@all.npz" ] || nice -n 19 $P scale_recall.py $O/recall_$(safe "$m").json --csls-ref 20000 --csls-k 5 --budgets 1000,3000 --sizes all --methods "$m" --dump-top contam/dump50kB --dump-n 300 --dump-seed 5 --dump-exclude contam/dump.t0@500000.npz > $O/recall_$(safe "$m").log 2>&1 || { echo "dump $m failed" >> $O/notes.txt; continue; }
  o=$O/middle2_B75_$(safe "$m").json; [ -s $o ] && continue
  X=$W/scratch/hb75_$(safe "$m"); mkdir -p $X
  $P -c "
import numpy as np
t = np.load('contam/dump50kB.$m@all.npz')['top'][:, :3000]; u = np.unique(t[t >= 0]); np.savetxt('$X/ids.txt', u, fmt='%d'); print(len(u))" > $X/ids.log || continue
  ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 flock /dev/shm/zerop_master/expand.lock $W/bin_fe/zerop_compact_v1 expand $D/zc/afdb $T/tier0_proj.f32 $X/ids.txt $X/afdb --gpu > $X/expand.log 2>&1 || { echo "expand $m failed" >> $O/notes.txt; continue; }
  MIDDLE_DIR=$MD MID_R3D_N=1000 nice -n 19 $P middle2.py "dump50kB.$m@all" 3000 $X/afdb $HB/qB $o > $o.log 2>&1 || echo "middle $m failed" >> $O/notes.txt
  rm -rf $X; rm -f $MD/*.cands
done
# Foldseek-GPU on B (padded DB from zr_e5 if kept, else rebuilt and removed)
PD=$W/scratch/nm_e5/mpad_all; own=0; [ -s $PD.done ] || { PD=$W/scratch/hb75_mpad; own=1; [ -s $PD.done ] || { $FG makepaddedseqdb $S/m_all $PD --threads 16 > $O/pad.log 2>&1 && echo ok > $PD.done; } || exit 1; }
for cfg in default einf ms10keinf; do L=$MD/fs/fsgpu_${cfg}_B75.tsv; [ -s $L ] && continue
  case $cfg in default) ARGS=""; MS=300;; einf) ARGS="-e inf"; MS=300;; ms10keinf) ARGS="--max-seqs 10000 -e inf"; MS=10000;; esac
  X=$W/scratch/hb75_fs_$cfg; rm -rf $X; mkdir -p $X
  $FG search $HB/fq $PD $X/aln $X/tmp --threads 16 -a --gpu 1 $ARGS > $O/fs_$cfg.log 2>&1 && $FG convertalis $HB/fq $PD $X/aln $L.tmp --format-output query,target,bits,alntmscore --threads 16 >> $O/fs_$cfg.log 2>&1 && mv $L.tmp $L
  rm -rf $X
done
[ $own = 1 ] && rm -rf $PD $PD.* ${PD}_*
# zerop v2 on B (DB rebuilt; diag Stage 1 + 3D, as the v2 scale table)
O3=$O; source $W/jobs/v2_lib.sh; O=$O3; export CUDA_VISIBLE_DEVICES=7
if [ ! -s $MD/v2/v2_diag_r3d_B75.tsv ]; then
  mkdir -p $D/qB; for f in $(cat $HB/queries.names); do ln -sf /home/noahh/frontier_testbed/data/scop/pdb/$f $D/qB/$f.pdb; done
  [ -s $D/qBdb.meta ] || $Z createdb $D/qB -o $D/qBdb --workers $TH > $O/v2_createdb_qB.log 2>&1
  v2_scope_db; X=$W/scratch/v2_afdb/afdb_all; mkdir -p $(dirname $X)
  [ -s $X.diag_d256_b1.diagidx ] || { $P $W/phase1/v2_afdb_db.py all $X > $O/v2_build.log 2>&1 && $Z compressca $X --delete-ca >> $O/v2_build.log 2>&1 && rm -f $X.tier0_fp16 && $Z diag-index $X --diag-d 256 --diag-bits 1 >> $O/v2_build.log 2>&1; }
  S4=$D/scope40
  $Z search $D/qBdb $S4 $GPU_FLAGS --stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $S4.diag_d256_b1.diagidx --rescore3d on --topk 1000 --max-out 1000 -o $MD/v2/scope.tsv > $O/v2_scope.log 2>&1 &&
  $Z search $D/qBdb $X $GPU_FLAGS --stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $X.diag_d256_b1.diagidx --rescore3d on --topk 1000 --max-out 1000 -o $MD/v2/afdb.tsv > $O/v2_afdb.log 2>&1 &&
  cat $MD/v2/scope.tsv $MD/v2/afdb.tsv > $MD/v2/v2_diag_r3d_B75.tsv
  rm -f $MD/v2/scope.tsv $MD/v2/afdb.tsv; rm -rf "${X:?}" "${X:?}".*
fi
cp -r $MD $O/lists_hb75
nice -n 19 $P holdB75_eval.py $O/holdB75.json 32 > $O/holdB75.log 2>&1
date -u +%FT%TZ > $O/E3_DONE
