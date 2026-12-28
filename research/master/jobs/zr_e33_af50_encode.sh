#!/bin/bash
# TIMEOUT: 80000
# NOSTEAL
# E33 (2026-12-28, STATUS "Planned" 3): the AFDB50 entries whose C-alpha record is in the first 88 GB of the archive (about 66 %) -> compact stores scratch/af50/store0.. (checked byte-identical to
# zcodec_v2 encode --beam 8 --kappa 0.2 on 25,000 entries). Input: the shared chunks of the FoldFusion lead (data/afdb50_large/READY). CA_DONE_zerop is NOT created here: the original records of the
# search hits are read from the same chunks later (zr_e34).
source /home/noahh/frontier_testbed/zerop_master/jobs/s_common.sh; O=$W/e_review/nm/e33; G=$W/scratch/af50; L=/home/noahh/frontier_testbed/data/afdb50_large; C=/dev/shm/foldfusion_master/afdb50_chunks; mkdir -p $O $G; rm -f $O/notes.txt
[ -e $O/E33_DONE ] && exit 0
for i in $(seq 1 1200); do [ -e $L/READY ] && break; sleep 60; done; [ -e $L/READY ] || { echo "no READY after 20 h" >> $O/notes.txt; exit 1; }
[ $(df -BG --output=avail / | tail -1 | tr -dc 0-9) -ge 160 ] || { echo "disk" >> $O/notes.txt; exit 1; }
echo "start $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/run.log; unset OMP_NUM_THREADS
source $W/jobs/af50_chunks.sh; af50_stream 2>> $O/run.log | gzip -dc 2>> $O/gzip.log | nice -n 19 $W/phase3/big/zstream encode $W/h_codec/models/v1_d0.45_afdb.zcm $L/fsdb/afdb50 $G/store 40 4000000 > $O/encode.jsonl 2>> $O/run.log || { echo "encode failed" >> $O/notes.txt; exit 1; }
grep -q '"done": true' $O/encode.jsonl || { echo "encode incomplete" >> $O/notes.txt; exit 1; }
du -sb $G >> $O/run.log; echo "end $(date -Is)" >> $O/run.log; date -u +%FT%TZ > $O/E33_DONE
