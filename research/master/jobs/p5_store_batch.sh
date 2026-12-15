# TIMEOUT: 3600
# phase 5 (coordinator item c): search straight from the compact store in batch mode = decode + featurise the whole
# store on the GPU once per query batch, then search. Times the full SCOPe40 expansion (GPU path, 3 repeats) and runs
# the tool search (default mode, all 11,211 queries) on the freshly expanded DB; accuracy must equal the stored DB's.
export TMPDIR=/dev/shm/zerop_master/tmp; mkdir -p $TMPDIR
W=/home/noahh/frontier_testbed/zerop_master; O=$W/phase5/store_batch; mkdir -p $O; P=/home/noahh/frontier_testbed/env/bin/python
T=/home/noahh/frontier_testbed/exp/gpu/compact/tables; S=/dev/shm/zerop_master/fe_scope_db; X=/dev/shm/zerop_master/p5_sb
mkdir -p $X; n=$(wc -l < /dev/shm/zerop_master/fs_scope/db.index); seq 0 $((n-1)) > $X/ids.txt
for i in 1 2 3; do
  [ -s $O/expand_gpu_$i.time.txt ] && continue
  rm -f $X/db.*; /usr/bin/time -v -o $O/expand_gpu_$i.time.txt.tmp env ZC_NULL_TABLE=$T/null_moments.f64 OMP_NUM_THREADS=16 $W/bin_fe/zerop_compact_v1 expand $S/store $T/tier0_proj.f32 $X/ids.txt $X/db --gpu > $O/expand_gpu_$i.log 2>&1 || exit 1
  mv $O/expand_gpu_$i.time.txt.tmp $O/expand_gpu_$i.time.txt
done
for f in z3t.f16 rt.f32 build.json; do ln -sf $S/$f $X/$f; done
for f in $S/db.*; do b=$(basename $f); [ -e $X/$b ] || ln -s $f $X/$b; done   # files the expansion does not write
[ -s $O/search_default.eval.txt ] || {
  /usr/bin/time -v -o $O/search_default.time.txt $P /home/noahh/zerop/scripts/zerop_fe.py search /dev/shm/zerop_master/fs_scope/db $X /dev/shm/zerop_master/runs/p5sb_default.tsv --mode default --timing-json $O/search_default.timing.json > $O/search_default.log 2>&1 || exit 1
  for s in all test; do echo "$s $($P $W/bin/zeval.py /dev/shm/zerop_master/runs/p5sb_default.tsv $s | head -1)"; done > $O/search_default.eval.txt.tmp && mv $O/search_default.eval.txt.tmp $O/search_default.eval.txt
  cmp <(cut -f1-3 /dev/shm/zerop_master/runs/p5sb_default.tsv) <(cut -f1-3 /dev/shm/zerop_master/runs/tool_default.tsv) > $O/identical_to_stored_db.txt 2>&1; echo "cmp exit $?" >> $O/identical_to_stored_db.txt
}
rm -rf $X
