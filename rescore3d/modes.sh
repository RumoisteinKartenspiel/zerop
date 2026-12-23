#!/bin/bash
# ranking variants on SCOPe40 / CATH: modes.sh scope|cath
set -e; W=/home/noahh/frontier_testbed/zerop_master; R=$W/phase3/rs; SH=/dev/shm/zerop_master; B=$1; X=$SH/e25_$B; export CUDA_VISIBLE_DEVICES=""; TH=48; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; MOD=$W/h_codec/models/v1_d0.45_afdb.zcm
if [ $B = scope ]; then Q=$SH/fs_scope/db; EX=$SH/h_codec/db/exact/raw.coords.bin; else Q=$SH/h_cath/fs/q1000; EX=$X/exact.coords.bin; fi
[ -s $X/keep/aln.index ] || { mkdir -p $X/keep; nice -n 19 $FG search $Q $X/mem $X/keep/aln $X/keep/tmp --threads $TH -a --prefilter-mode 1 --max-seqs 10000 -e inf > $X/keep/log 2>&1; rm -rf $X/keep/tmp; }
export ZRESC_RANK=tm,btm,max,geo,bmax,bgeo,bits
nice -n 19 $R/zresc $MOD $X/mem.key2id.u32 $X/keep/aln $Q.lookup $EX $X/m_dp $TH 2 3000 1000 $X/store; nice -n 19 $R/zresc $MOD $X/mem.key2id.u32 $X/keep/aln $Q.lookup $EX $X/m_fast $TH 0 0 1000 $X/store
