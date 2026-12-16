# TIMEOUT: 21600
# E4a (review 2026-12-16; runs on queue foldfusion = GPU 7, which had no work left): official Foldseek-GPU (da3e122) at
# 0.5 / 5 / 7.5 M with the protocol e-value: default max-seqs -e inf, and --max-seqs 10000 -e inf; 300 set-A TEST queries;
# DB GPU-resident via gpuserver; 3 timed repeats (16 threads), list from repeat 1 (query,target,bits,alntmscore).
# Lists are named so truth5M_eval.py / truth_eval.py / e_paired.py pick them up; the ms10k -e inf lists are also the
# candidate source of the TM-align rerank baseline (e4b_rerank_tm.sh).
export TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu
S=/dev/shm/zerop_master/fs_scale; O=$W/e_review/e4; mkdir -p $O
GI=${CUDA_VISIBLE_DEVICES%%,*}
nvidia-smi --query-gpu=index,name,uuid --format=csv > $O/gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu.csv; $FG version > $O/version.txt
gpu_free() { local i u; for i in 1 2 3 4 5; do u=$(nvidia-smi -i $GI --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' '); [ "$u" -le 2 ] || return 1; sleep 1; done; return 0; }
G75=$W/scratch/e4_fsg75
if [ ! -s $G75/mpad.done ]; then mkdir -p $G75; $FG makepaddedseqdb $S/m_all $G75/mpad --threads 16 > $G75/prep.log 2>&1 || exit 1; echo ok > $G75/mpad.done; fi
for x in 500000:$W/scratch/fsg_500000/mpad:/dev/shm/zerop_master/fs_fixed/fsgpu_%s_500000.tsv \
         5000000:$W/scratch/fsg_5000000/mpad:$W/scratch/fsg_5000000/fsgpu_%s_5000000.tsv \
         all:$G75/mpad:$S/fs_gpu_%s_all.tsv; do
  n=${x%%:*}; r=${x#*:}; DB=${r%%:*}; PAT=${r#*:}
  for cfg in einf ms10keinf; do
    [ $n = 500000 ] && [ $cfg = einf ] && continue
    case $cfg in einf) ARGS="-e inf"; MS=1000;; ms10keinf) ARGS="--max-seqs 10000 -e inf"; MS=10000;; esac
    tag=fsgpu_${cfg}_$n; L=$(printf "$PAT" $cfg); [ -s $O/${tag}_r3.json ] && [ -s $L ] && continue
    $FG gpuserver ${DB}_ss --max-seqs $MS --db-load-mode 0 > $O/${tag}_server.log 2>&1 & SRV=$!
    sleep 30; SV=""; kill -0 $SRV 2>/dev/null && SV="--gpu-server 1"
    for rep in 1 2 3; do [ -s $O/${tag}_r$rep.json ] && continue
      until gpu_free; do sleep 30; done
      X=$W/scratch/e4_$tag; rm -rf "${X:?}"; mkdir -p $X; L0=$(cut -d' ' -f1 /proc/loadavg)
      t0=$(date +%s.%N); $FG search $S/q $DB $X/aln $X/tmp --threads 16 -a --gpu 1 $SV $ARGS > $O/${tag}_r$rep.log 2>&1 || { kill $SRV 2>/dev/null; exit 1; }; t1=$(date +%s.%N)
      echo "{\"tag\": \"$tag\", \"rep\": $rep, \"cmd\": \"foldseek-gpu search q $(basename $DB) aln tmp --threads 16 -a --gpu 1 $SV $ARGS\", \"wall_s\": $(echo "$t1 - $t0" | bc), \"n_queries\": 300, \"gpu_resident_server\": \"${SV:-no}\", \"load_start\": $L0, \"load_end\": $(cut -d' ' -f1 /proc/loadavg), \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\", \"version\": \"$(cat $O/version.txt)\", \"date\": \"$(date -u +%FT%TZ)\"}" > $O/${tag}_r$rep.json
      if [ $rep = 1 ]; then $FG convertalis $S/q $DB $X/aln $L.tmp --format-output query,target,bits,alntmscore --threads 16 >> $O/${tag}_r1.log 2>&1 && mv $L.tmp $L || { kill $SRV 2>/dev/null; exit 1; }; fi
      rm -rf "${X:?}"
    done
    [ -n "$SRV" ] && kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  done
done
rm -rf "${G75:?}"
date -u +%FT%TZ > $O/DONE_e4a; exit 0
