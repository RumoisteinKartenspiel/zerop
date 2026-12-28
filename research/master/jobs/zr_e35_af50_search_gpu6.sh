#!/bin/bash
# TIMEOUT: 100000
# NOSTEAL
# E35 (2026-12-28, STATUS "Planned" 3): the whole search end to end on the full AFDB50 as far as its C-alpha records were received (about 80 % of 66.7 M entries, the first ones of the archive) + SCOPe40.
# Compact database scratch/af50/store* (E33) + SCOPe store. (1) start of a session: zload; (2) Foldseek-GPU string scan through its GPU server, 10,000 hits, + second stage (trace decoded on the GPU; CPU version for
# comparison), 300 queries of set A in one batch, 3 repeats without a foreign GPU process, load recorded; (3) lists for sets A and B, all rankings. The lists are scored in zr_e36 (CPU).
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh; O=$W/e_review/nm/e35; G=$W/scratch/af50; M=$G/mem; R=/dev/shm/zerop_master/af50; mkdir -p $O $M; export CUDA_VISIBLE_DEVICES=6 TMPDIR=$G; unset OMP_NUM_THREADS; rm -f $O/notes.txt
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master; MOD=$W/h_codec/models/v1_d0.45_afdb.zcm; QC=$S/h_codec/db/exact/raw.coords.bin; fail() { echo "$1" >> $O/notes.txt; exit 1; }
for i in $(seq 1 900); do [ -e $W/e_review/nm/e33/E33_DONE ] && [ -e $W/e_review/nm/e30/E30b_DONE ] && break; [ -s $W/e_review/nm/e33/notes.txt ] && fail "encoding failed"; sleep 60; done; [ -e $W/e_review/nm/e33/E33_DONE ] || fail "no stores"
n=$(ls $G/store*.zcd | wc -l); [ $n -le 15 ] || fail "too many stores"; ST=""; for ((r=0; r<n; r++)); do ST="$ST $G/store$r"; done; ST="$ST $W/scratch/zc75/store8"; cp $S/h_codec/db/exact/raw.names.txt $G/scope.names
# 3Di strings on the RAM disk if the 150 GB budget of this project allows it, everything else on disk (page cache)
if [ ! -s $M/ok ]; then used=$(du -s --block-size=1G $S | cut -f1); [ $used -le 134 ] && [ $(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9) -ge 60 ] && { mkdir -p $R; ln -sfn $R/db_ss $M/db_ss; echo "3Di in RAM (project $used GB)" >> $O/run.log; }
  tot=$(du -s --block-size=1G /home/noahh/frontier_testbed | cut -f1); echo "test bed $tot GB before zload" >> $O/run.log; [ $tot -le 478 ] || fail "disk rule: $tot GB"
  nice -n 19 $W/phase3/rs/zload load $MOD $M/db 40 $ST > $O/load.json || fail "zload"; echo "load $(cat /proc/loadavg)" >> $O/run.log; echo ok > $M/ok; fi
cat $M/db_ss > /dev/null; gpu_wait_free 6 1440 >> $O/gpu.log || exit 1
$FG gpuserver $M/db_ss --max-seqs 10000 --db-load-mode 0 > $O/server.log 2>&1 & SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT; sleep 240; kill -0 $SRV 2>/dev/null || fail "server failed"; echo "server $(nvidia-smi -i 6 --query-gpu=memory.used --format=csv,noheader)" >> $O/run.log
FS="--threads 16 -a --gpu 1 --gpu-server 1 --max-seqs 10000 -e inf"
search() { echo "rm -rf $G/$1; mkdir -p $G/$1; $FG search $2 $M/db $G/$1/aln $G/$1/tmp $FS > $O/fs_$1.log && rm -rf $G/$1/tmp"; }
Z() { echo "$W/phase3/rs_gpu/$1 $MOD $M/db.key2id.u32 $G/$2/aln $3.lookup $QC $G/$4 16 $5 $6 1000 $ST"; }
t() { $P $W/jobs/quiet_run.py 6 3 $O/time_$1.json 300 -- bash -c "$2" >> $O/log_$1.txt 2>&1 || echo "timing $1 incomplete" >> $O/notes.txt; }
QA=$S/fs_scale/q; QB=$S/p1hb/fq
t scan_align "$(search A $QA)"
t whole_gpu "$(search A $QA) && $(Z zresc_gpu A $QA t.tsv 2 3000)"; t whole_cpu "$(search A $QA) && $(Z zresc A $QA t.tsv 2 3000)"; t fast_gpu "$(search A $QA) && $(Z zresc_gpu A $QA t.tsv 0 0)"
bash -c "$(search B $QB)" || fail "search B"; kill $SRV; wait $SRV 2>/dev/null; trap - EXIT
export ZRESC_RANK=tm,bgeo; for s in A B; do [ $s = A ] && q=$QA || q=$QB; $(Z zresc_gpu $s $q dp3k.$s 2 3000) >> $O/lists.jsonl || fail "zresc $s"; $(Z zresc_gpu $s $q fast.$s 0 0) >> $O/lists.jsonl || fail "zresc fast $s"; done
rm -f $G/t.tsv; cp $G/dp3k.* $G/fast.* $O/ 2>/dev/null
# 5-bit scan on the same strings: memory and time next to the unmodified library
E34_DB=$M/db_ss E34_OUT=$O/scan5 E34_WAIT=240 bash $W/jobs/zr_e34_scan5_gpu6.sh > $O/scan5.log 2>&1 || echo "5-bit scan incomplete" >> $O/notes.txt
rm -rf $R; rm -f $M/db_ss $M/ok; echo "end $(date -Is)" >> $O/run.log; date -u +%FT%TZ > $O/E35_LISTS; [ -s $O/notes.txt ] || date -u +%FT%TZ > $O/E35_DONE
