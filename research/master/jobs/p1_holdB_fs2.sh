# TIMEOUT: 3600
# Hold-out B, remaining competitor settings: Foldseek-GPU --max-seqs 10000 -e 10, Foldseek -s 4 and --max-seqs 100000 -e 10
# (8 threads, not timed), lists into p1hb/fs, then holdB_eval + rows.
cd /home/noahh/frontier_testbed/zerop_master/phase1; P=/home/noahh/frontier_testbed/env/bin/python; export TMPDIR=/dev/shm/zerop_master/tmp
W=/home/noahh/frontier_testbed/zerop_master; H=$W/phase1/holdB; MD=/dev/shm/zerop_master/p1hb; FD=$MD/fs; X=$W/scratch/fsg_500000
FS=/home/noahh/programs/foldseek/bin/foldseek; FG=/home/noahh/frontier_testbed/foldfusion_master/tools/bin/foldseek-gpu
fsrun() {  # fsrun TAG BIN DB ARGS...
  local t=$1 B=$2 M=$3; shift 3; [ -s $FD/$t.tsv ] && return 0; rm -rf $MD/a_$t* $MD/t_$t
  $B search $MD/fq $M $MD/a_$t $MD/t_$t --threads 8 -a "$@" > $H/$t.log 2>&1 || return 1
  $B convertalis $MD/fq $M $MD/a_$t $FD/$t.tsv.tmp --format-output query,target,bits,alntmscore --threads 8 >> $H/$t.log 2>&1 && mv $FD/$t.tsv.tmp $FD/$t.tsv || return 1
  rm -rf $MD/a_$t* $MD/t_$t; }
fsrun fsgpu_ms10k_B $FG $X/mpad --gpu 1 --max-seqs 10000 -e 10 || exit 1
fsrun fs_s4_B $FS $X/m -s 4 || exit 1
fsrun fs_ms100k_B $FS $X/m -s 9.5 --max-seqs 100000 -e 10 || exit 1
$P holdB_eval.py $H/dense_B.tm04.tsv $MD $FD $H/holdB_eval.json > $H/holdB_eval.txt 2>&1 || exit 1
$P holdB_rows.py || exit 1
exit 0
