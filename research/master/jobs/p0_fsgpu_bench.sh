# TIMEOUT: 43200
# Owner 08:10: official Foldseek-GPU (foldseek-gpu da3e122) as a first-class Foldseek row on SCOPe40 (all 11,211 queries vs
# all) and CATH S40 (1,000-query panel vs 30,744), GPU 6 (lane zerop). Foldseek-GPU runs the ungapped prefilter on the GPU
# and the gapped 3Di+AA alignment (structurealign) on the CPU (16 threads). DB GPU-resident via `foldseek-gpu gpuserver`
# (one server per DB and max-seqs; searches with --gpu 1 --gpu-server 1). Settings: default; default -e inf; --max-seqs
# = number of targets (largest that fits; fallback 10000) -e inf. 3 timed repeats each, list from repeat 1. Before each
# timed repeat wait until GPU 6 is idle (utilisation <= 2 %); other GPU-6 processes and CPU load are recorded. Exact command lines, load and GPU recorded in the JSON records.
export TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; P=/home/noahh/frontier_testbed/env/bin/python
O=$W/phase0/foldseek_gpu; G=$W/scratch/fsgpu_bench; mkdir -p $O $G
SDB=/dev/shm/zerop_master/fs_scope/db; H=$W/h_cath; CDB=$H/data/fsdb/cath40; CQ=/dev/shm/zerop_master/h_cath/fs/q1000; CR=/dev/shm/zerop_master/h_cath/runs
nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv > $O/gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> $O/gpu.csv; $FG version > $O/version.txt
gpu_free() {  # GPU 6 idle: utilisation <= 2 % in 10 samples 1 s apart (a FoldFusion CPU-bound job keeps an idle GPU context
  # on GPU 6 for hours: 0 % utilisation, 530 MiB; its presence is recorded in each JSON as other_gpu6_procs_end)
  local i u; for i in 1 2 3 4 5 6 7 8 9 10; do u=$(nvidia-smi -i 6 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' '); [ "$u" -le 2 ] || return 1; sleep 1; done; return 0; }
for db in scope cath; do
  if [ $db = scope ]; then T=$SDB; Q=$SDB; NT=11211; NQ=11211; else T=$CDB; Q=$CQ; NT=30744; NQ=1000; fi
  [ -s $G/${db}_pad.done ] || { rm -rf $G/${db}_pad*; $FG makepaddedseqdb $T $G/${db}_pad --threads 16 > $G/${db}_pad.log 2>&1 && echo ok > $G/${db}_pad.done || exit 1; }
  for cfg in default default_einf maxall_einf; do
    case $cfg in default) ARGS=""; MS=1000;; default_einf) ARGS="-e inf"; MS=1000;; maxall_einf) ARGS="--max-seqs $NT -e inf"; MS=$NT;; esac
    tag=fsgpu_${cfg}_${db}; [ -s $O/${tag}_r3.json ] && continue
    # GPU-resident server for this max-seqs
    $FG gpuserver $G/${db}_pad_ss --max-seqs $MS --db-load-mode 0 > $O/${tag}_server.log 2>&1 & SRV=$!
    sleep 30; kill -0 $SRV 2>/dev/null || { echo "gpuserver failed for $tag" >> $O/notes.txt; SRV=""; [ $cfg = maxall_einf ] && { ARGS="--max-seqs 10000 -e inf"; MS=10000; tag=fsgpu_ms10k_einf_${db}; $FG gpuserver $G/${db}_pad_ss --max-seqs 10000 > $O/${tag}_server.log 2>&1 & SRV=$!; sleep 20; }; }
    SV=""; [ -n "$SRV" ] && kill -0 $SRV 2>/dev/null && SV="--gpu-server 1"
    for r in 1 2 3; do [ -s $O/${tag}_r$r.json ] && continue
      until gpu_free; do sleep 30; done   # strict: never time while another GPU-6 job runs (owner 08:10)
      rm -rf $G/aln_$tag* $G/tmp_$tag; L0=$(cut -d' ' -f1 /proc/loadavg)
      CMD="foldseek-gpu search $(basename $Q) ${db}_pad aln tmp --threads 16 -a --gpu 1 $SV $ARGS"
      t0=$(date +%s.%N); $FG search $Q $G/${db}_pad $G/aln_$tag $G/tmp_$tag --threads 16 -a --gpu 1 $SV $ARGS > $O/${tag}_r$r.log 2>&1 || { echo "search failed $tag r$r (server: ${SV:-no}); retry without server" >> $O/notes.txt; [ -n "$SV" ] || break; SV=""; CMD="${CMD/ --gpu-server 1/}"; rm -rf $G/aln_$tag* $G/tmp_$tag; t0=$(date +%s.%N); $FG search $Q $G/${db}_pad $G/aln_$tag $G/tmp_$tag --threads 16 -a --gpu 1 $ARGS > $O/${tag}_r$r.log 2>&1 || break; }; t1=$(date +%s.%N)
      OTH=$(nvidia-smi -i 6 --query-compute-apps=pid --format=csv,noheader | grep -v "^${SRV:-x}$" | wc -l)
      echo "{\"tag\": \"$tag\", \"rep\": $r, \"cmd\": \"$CMD\", \"wall_s\": $(echo "$t1 - $t0" | bc), \"n_queries\": $NQ, \"ms_per_query\": $(echo "($t1 - $t0) * 1000 / $NQ" | bc -l), \"gpu_resident_server\": \"${SV:-no}\", \"load_start\": $L0, \"load_end\": $(cut -d' ' -f1 /proc/loadavg), \"other_gpu6_procs_end\": $OTH, \"cuda_visible\": \"$CUDA_VISIBLE_DEVICES\", \"threads\": 16, \"version\": \"$(cat $O/version.txt)\", \"date\": \"$(date -u +%FT%TZ)\"}" > $O/${tag}_r$r.json
      if [ $r = 1 ]; then
        if [ $db = scope ]; then
          $FG convertalis $Q $G/${db}_pad $G/aln_$tag $G/$tag.raw --format-output query,target,bits,evalue --threads 16 >> $O/${tag}_r1.log 2>&1 || exit 1
          sed 's/\.pdb\t/\t/; s/\.pdb\t/\t/' $G/$tag.raw > /dev/shm/zerop_master/fs_scope/$tag.tsv; rm -f $G/$tag.raw
        else
          $FG convertalis $Q $G/${db}_pad $G/aln_$tag $CR/$tag.tsv --format-output query,target,bits,evalue --threads 16 >> $O/${tag}_r1.log 2>&1 || exit 1
        fi
      fi
      rm -rf $G/aln_$tag* $G/tmp_$tag
    done
    [ -n "$SRV" ] && { kill $SRV; wait $SRV 2>/dev/null; }; SRV=""
  done
done
# evaluation (CPU): SCOPe all/test/dev with zeval; CATH with the harness evaluator, paired vs 0p exhaustive
for f in /dev/shm/zerop_master/fs_scope/fsgpu_*_scope.tsv; do t=$(basename $f .tsv); [ -s $O/eval_$t.json ] && continue
  $P - $f $O/eval_$t.json <<'PY' || exit 1
import sys, json
sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/bin"); import zeval
f, out = sys.argv[1:]; res = {}
for qs in ("all", "test", "dev"):
    E = zeval.scope_evaluator(qs); r = E.eval_tsv(f); res[qs] = {"summary": r["summary"], **{k: r[k] for k in r if k.startswith("sens")}}
    print(qs, zeval.fmt(r))
json.dump(res, open(out, "w"), indent=1)
PY
done
for f in $CR/fsgpu_*_cath.tsv; do t=$(basename $f .tsv); [ -s $H/records/eval_$t.json ] && continue
  $P -I $H/scripts/zeval.py $f --json $H/records/eval_$t.json --ref $CR/gpu_dense_r3d_aa14.tsv > $H/records/eval_$t.log 2>&1 || exit 1
done
rm -rf $G
exit 0
