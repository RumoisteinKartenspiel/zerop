#!/bin/bash
# TIMEOUT: 230000
# NOSTEAL
# E24 (2026-12-23): measured time of the whole search on the compact database without feature computation: Foldseek-GPU string search without C-alpha (10,000 candidates), then phase3/rs/zresc (decode, superpose,
# dynamic programming, output), one command, batch of 300 set-A queries, 7.5 M, one A40, 16 threads. Same day and method: Foldseek-GPU without and with C-alpha. Three repeats each without a foreign GPU process.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh; O=$W/e_review/nm/e24; G=$W/scratch/e24; mkdir -p $O; export CUDA_VISIBLE_DEVICES=6; unset OMP_NUM_THREADS
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; F=$W/scratch/nm_e5; LZ=/dev/shm/zerop_master/lz; ST=""; for r in 0 1 2 3 4 5 6 7; do ST="$ST $LZ/store$r"; done
[ -s $G/noca.index ] && [ -s $G/key2id.u32 ] && [ -s $LZ/store7.zcd ] && [ -s $F/mpad_all.done ] || { echo "inputs missing" >> $O/notes.txt; exit 1; }
gpu_wait_free 6 3800 >> $O/gpu.log || exit 1
$FG gpuserver $G/noca_ss --max-seqs 10000 --db-load-mode 0 > $O/server.log 2>&1 & SRV=$!; sleep 60; kill -0 $SRV 2>/dev/null || { echo "server failed" >> $O/notes.txt; exit 1; }
FSS="rm -rf $G/x; mkdir -p $G/x; $FG search $S/q $G/noca $G/x/aln $G/x/tmp --threads 16 -a --gpu 1 --gpu-server 1 --max-seqs 10000 -e inf"
Z="$W/phase3/rs/zresc $W/h_codec/models/v1_d0.45_afdb.zcm $G/key2id.u32 $G/x/aln $S/q.lookup /dev/shm/zerop_master/h_codec/db/exact/raw.coords.bin"
t() { $P $W/jobs/quiet_run.py 6 3 $O/time_$1.json 300 -- bash -c "$2" >> $O/log_$1.txt 2>&1 || echo "timing $1 incomplete" >> $O/notes.txt; }
t dp3k "$FSS > $O/fs.log && $Z $G/dp3k.tsv 16 2 3000 1000 $ST $G/scope"
t fast "$FSS > $O/fs.log && $Z $G/fast.tsv 16 0 0 1000 $ST $G/scope"
t noca "$FSS"
kill $SRV; wait $SRV 2>/dev/null
$FG gpuserver $F/mpad_all_ss --max-seqs 10000 --db-load-mode 0 > $O/server_ca.log 2>&1 & SRV=$!; sleep 60
t ca "rm -rf $G/x; mkdir -p $G/x; $FG search $S/q $F/mpad_all $G/x/aln $G/x/tmp --threads 16 -a --gpu 1 --gpu-server 1 --max-seqs 10000 -e inf"
kill $SRV; wait $SRV 2>/dev/null; rm -rf $G/x; cp $G/dp3k.tsv $G/fast.tsv $O/
[ -s $O/notes.txt ] || date -u +%FT%TZ > $O/E24_DONE
