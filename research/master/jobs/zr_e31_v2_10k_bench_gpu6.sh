#!/bin/bash
# TIMEOUT: 40000
# NOSTEAL
# E31 (2026-12-28, STATUS "What is missing" 1): zerop v2 (upstream b369db8 of 2026-12-17, MIT licence; the licence changed on 2026-12-25) with 10,000 candidates on SCOPe40 and CATH S40. Same flags as the
# 1,000-candidate rows of 2026-12-17 (v2_10_bench) and as E21 at 7.5 M. Three repeats; every record carries the load of the machine at the start.
V2_OUT=/home/noahh/frontier_testbed/zerop_master/e_review/nm/e31; source /home/noahh/frontier_testbed/zerop_master/jobs/v2_lib.sh; source $W/jobs/gpu_guard.sh; G=$W/scratch/e31; mkdir -p $G; export CUDA_VISIBLE_DEVICES=6; rm -f $O/notes.txt
[ "$(git -C $V2 rev-parse --short HEAD)" = b369db8 ] || { echo "wrong commit" >> $O/notes.txt; exit 1; }
S=$D/scope40; C=$D/cath40; for f in $S $C; do [ -s $f.diag_d256_b1.diagidx ] || { echo "index missing $f" >> $O/notes.txt; exit 1; }; done
gpu_wait_free 6 1440 >> $O/gpu.log || exit 1
F="$GPU_FLAGS --stage1-mode diag --diag-d 256 --diag-bits 1 --rescore3d on --topk 10000 --max-out 1000"
for r in 1 2 3; do rec scope_k10k_r$r $G/scope_r$r.tsv $Z search $S $S $F --diag-load-index $S.diag_d256_b1.diagidx -o $G/scope_r$r.tsv --timing-json $O/rec/scope_k10k_r$r.timing.json
  rec cath_k10k_r$r $G/cath_r$r.tsv $Z search $D/cathq1000 $C $F --diag-load-index $C.diag_d256_b1.diagidx -o $G/cath_r$r.tsv --timing-json $O/rec/cath_k10k_r$r.timing.json; done
export CUDA_VISIBLE_DEVICES=""; for b in scope cath; do $P $W/phase1/e31_eval.py $b $G/${b}_r1.tsv $O/eval_$b.json > $O/eval_$b.log 2>&1 || echo "eval $b failed" >> $O/notes.txt; done
rm -f $G/scope_r[23].tsv $G/cath_r[23].tsv; [ -s $O/notes.txt ] && exit 1; date -u +%FT%TZ > $O/E31_DONE
