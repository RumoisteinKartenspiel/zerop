# TIMEOUT: 14400
# coordinator 22:40 item (3)/(4): Foldseek-GPU (foldfusion_master/tools/bin/foldseek-gpu, da3e122, read-only use) on the
# nested 0.5 M and 5 M subsets, same 300 TEST queries, GPU 6 + 16 threads: default and --max-seqs 10000 -e 10.
# Subset DBs are built so that every component (incl. headers) is subset (the createsubdb header bug of p8_fs_*), checked
# by line counts. SCOPe-label recall via fs_scale_eval.py; 0.5 M lists aligned by 0p for the structure truth.
export TMPDIR=/dev/shm/zerop_master/tmp
FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu; FS=/home/noahh/programs/foldseek/bin/foldseek
P=/home/noahh/frontier_testbed/env/bin/python; A=/home/noahh/frontier_testbed/data/afdb50_sample/fsdb/afdb50; Q=/dev/shm/zerop_master/fs_scope/db
W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase8/fs_gpu; S=/dev/shm/zerop_master/fs_scale; mkdir -p $O
for n in 500000 5000000; do
  X=$W/scratch/fsg_$n; mkdir -p $X; sub=$X/a; M=$X/m; MP=$X/mpad
  if [ ! -s $MP.done ]; then rm -rf $X; mkdir -p $X
    $FS createsubdb $S/afdb_$n.keys $A $sub --subdb-mode 1 >> $O/prep_$n.log 2>&1 || exit 1
    for e in _ss _ca _h; do rm -f $sub$e $sub$e.index $sub$e.dbtype; $FS createsubdb $S/afdb_$n.keys $A$e $sub$e --subdb-mode 1 >> $O/prep_$n.log 2>&1 || exit 1; done
    for e in "" _ss _ca _h; do c=$(wc -l < $sub$e.index); [ $c -eq $n ] || { echo "subset $e has $c entries, expected $n"; exit 1; }; done
    for e in "" _ss _ca _h; do $FS concatdbs $Q$e $sub$e $M$e --threads 16 >> $O/prep_$n.log 2>&1 || exit 1; done
    for e in "" _ss _ca _h; do c=$(wc -l < $M$e.index); [ $c -eq $((n + 11211)) ] || { echo "concat $e has $c entries"; exit 1; }; done
    $FG makepaddedseqdb $M $MP --threads 16 >> $O/prep_$n.log 2>&1 || exit 1
    echo ok > $MP.done; rm -rf $sub $sub.* ${sub}_*   # keep $M: the padded DB links its aa/ca/h parts to it
  fi
  for cfg in default ms10k; do t=fsgpu_${cfg}_$n; [ -s $O/$t.json ] && continue
    args=""; [ $cfg = ms10k ] && args="--max-seqs 10000 -e 10"
    t0=$(date +%s.%N); $FG search $S/q $MP $X/aln_$t $X/tmp_$t --gpu 1 --threads 16 -a $args > $O/$t.log 2>&1 || exit 1; t1=$(date +%s.%N)
    $FG convertalis $S/q $MP $X/aln_$t $X/$t.tsv --format-output query,target,bits,alntmscore --threads 16 >> $O/$t.log 2>&1 || exit 1
    echo "{\"wall_s\": $(echo "$t1 - $t0" | bc), \"load\": \"$(cut -d' ' -f1-3 /proc/loadavg)\", \"args\": \"--gpu 1 $args\"}" > $O/$t.time.json
    $P $W/phase8/fs_scale_eval.py $X/$t.tsv $S/queries.names $O/$t.json.tmp && mv $O/$t.json.tmp $O/$t.json || exit 1
    mkdir -p /dev/shm/zerop_master/fs_fixed; [ $n = 500000 ] && cp $X/$t.tsv /dev/shm/zerop_master/fs_fixed/$t.tsv
    rm -rf $X/tmp_$t $X/aln_$t*
  done
  [ $n = 500000 ] && { cd $W/phase1 && for cfg in default ms10k; do CUDA_PATH=/usr $P align_lists.py /dev/shm/zerop_master/fs_fixed/fsgpu_${cfg}_500000.tsv 1000 fsgpu_${cfg}_500000 || exit 1; done; cd - >/dev/null; }
done
