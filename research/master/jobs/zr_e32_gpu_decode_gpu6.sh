#!/bin/bash
# TIMEOUT: 20000
# NOSTEAL
# E32 (2026-12-28, STATUS "Planned" 1): decode of the coarse trace on the GPU inside the second stage (phase3/rs_gpu/zresc_gpu). This job: same input for the CPU and the GPU version (one string search of the 300
# set-A queries on the compact 7.5 M database, 10,000 hits each) and a byte-by-byte comparison of the result lists. Stage times here are taken on a loaded machine (load recorded): quiet times come from E39.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh; O=$W/e_review/nm/e32; G=$W/scratch/e32; mkdir -p $O $G; export CUDA_VISIBLE_DEVICES=6 TMPDIR=$G; unset OMP_NUM_THREADS; rm -f $O/notes.txt
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; C=$W/scratch/zc75; M=$G/mem; ST=""; for r in 0 1 2 3 4 5 6 7 8; do ST="$ST $C/store$r"; done; MOD=$W/h_codec/models/v1_d0.45_afdb.zcm; mkdir -p $M
gpu_wait_free 6 1440 >> $O/gpu.log || exit 1
[ -s $M/db.key2id.u32 ] && [ -s $M/ok ] || { nice -n 19 $W/phase3/rs/zload load $MOD $M/db 16 $ST > $O/load.json && echo ok > $M/ok; } || exit 1
[ -s $G/aln.ok ] || { rm -rf $G/x; mkdir -p $G/x; nice -n 19 $FG search $S/q $M/db $G/x/aln $G/x/tmp --threads 16 -a --gpu 1 --max-seqs 10000 -e inf > $O/fs.log 2>&1 && rm -rf $G/x/tmp && echo ok > $G/aln.ok; } || { echo "search failed" >> $O/notes.txt; exit 1; }
for r in 1 2; do for v in zresc zresc_gpu; do for m in "dp3k 2 3000" "fast 0 0"; do set -- $m
  echo "{\"version\": \"$v\", \"mode\": \"$1\", \"rep\": $r, \"load\": $(cut -d' ' -f1 /proc/loadavg), \"r\": $($W/phase3/rs_gpu/$v $MOD $M/db.key2id.u32 $G/x/aln $S/q.lookup /dev/shm/zerop_master/h_codec/db/exact/raw.coords.bin $G/$v.$1.tsv 16 $2 $3 1000 $ST)}" >> $O/stage.jsonl || echo "$v $1 failed" >> $O/notes.txt; done; done; done
for m in dp3k fast; do echo "$m: lines $(wc -l < $G/zresc.$m.tsv), differing lines CPU/GPU $(cmp -s $G/zresc.$m.tsv $G/zresc_gpu.$m.tsv && echo 0 || diff $G/zresc.$m.tsv $G/zresc_gpu.$m.tsv | grep -c '^<')"; done > $O/identity.txt
echo "dp3k against the list of 2026-12-24: differing lines $(diff $G/zresc.dp3k.tsv $W/e_review/nm/e24/dp3k.tsv | grep -c '^<')" >> $O/identity.txt; cat $O/identity.txt $O/stage.jsonl
[ -s $O/notes.txt ] && exit 1; date -u +%FT%TZ > $O/E32_DONE
