#!/bin/bash
# TIMEOUT: 60000
# NOSTEAL
# E39 (2026-12-28): time of the whole search with the trace decoded on the GPU against the CPU version, 7.5 M, 300 set-A queries, 16 threads, same day and method as E24 (which had loads of 50 to 77). Runs only below a load
# of 80; goes behind other jobs of the lane while the machine is busier, and gives up without recording times if it stays busy.
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; source $W/jobs/gpu_guard.sh; source $W/jobs/quiet_gate.sh; O=$W/e_review/nm/e39; G=$W/scratch/e32; M=$G/mem; mkdir -p $O; [ -e $O/E39_DONE ] && exit 0; [ -s $M/ok ] || { echo "E32 inputs missing" >> $O/notes.txt; exit 1; }
quiet_gate $W/jobs/zr_e39_quiet_time_gpu6.sh zerop zr_e39_quiet_time_gpu6 80 14 || { echo "machine stayed busy, no times recorded" >> $O/notes.txt; exit 1; }
export CUDA_VISIBLE_DEVICES=6 TMPDIR=$G; unset OMP_NUM_THREADS; gpu_wait_free 6 600 >> $O/gpu.log || exit 1
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; S=/dev/shm/zerop_master/fs_scale; C=$W/scratch/zc75; MOD=$W/h_codec/models/v1_d0.45_afdb.zcm; ST=""; for r in 0 1 2 3 4 5 6 7 8; do ST="$ST $C/store$r"; done
$FG gpuserver $M/db_ss --max-seqs 10000 --db-load-mode 0 > $O/server.log 2>&1 & SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT; sleep 60; kill -0 $SRV 2>/dev/null || { echo "server failed" >> $O/notes.txt; exit 1; }
F="rm -rf $G/y; mkdir -p $G/y; $FG search $S/q $M/db $G/y/aln $G/y/tmp --threads 16 -a --gpu 1 --gpu-server 1 --max-seqs 10000 -e inf > $O/fs.log"
Z() { echo "$W/phase3/rs_gpu/$1 $MOD $M/db.key2id.u32 $G/y/aln $S/q.lookup /dev/shm/zerop_master/h_codec/db/exact/raw.coords.bin $G/y.tsv 16 $2 $3 1000 $ST"; }
t() { $P $W/jobs/quiet_run.py 6 3 $O/time_$1.json 300 -- bash -c "$2" >> $O/log_$1.txt 2>&1 || echo "timing $1 incomplete" >> $O/notes.txt; }
t dp3k_gpu "$F && $(Z zresc_gpu 2 3000)"; t dp3k_cpu "$F && $(Z zresc 2 3000)"; t fast_gpu "$F && $(Z zresc_gpu 0 0)"; t fast_cpu "$F && $(Z zresc 0 0)"; t noca "$F"
rm -rf $G/y $G/y.tsv; [ -s $O/notes.txt ] || { rm -rf $G; date -u +%FT%TZ > $O/E39_DONE; }
