#!/bin/bash
# zerop (17 December build, MIT; the current one gives the same output) on the 487 queries from unseen development folds (val.names) at 7.5 M, same recipe as v2_20_scale.sh. Database in shared memory, built once.
set -e; W=/home/noahh/frontier_testbed/zerop_master; Z=/home/noahh/zerop_v2/.venv/bin/zerop; P=/home/noahh/frontier_testbed/env/bin/python; L=/home/noahh/frontier_testbed/atlas/logs; O=/dev/shm/zerop_master/dev/v2; mkdir -p $O/pdb; cd $O
export OMP_NUM_THREADS=24 NUMBA_NUM_THREADS=24 OPENBLAS_NUM_THREADS=8 TMPDIR=$O CUDA_VISIBLE_DEVICES=6
[ -s q.meta ] || { while read n; do n=${n%.pdb}; ln -sf /home/noahh/frontier_testbed/data/scop/pdb/$n pdb/$n.pdb; done < ../q.names; $Z createdb pdb -o q --workers 8; }
[ -s all.diag_d256_b1.diagidx ] || { $P $W/phase1/v2_afdb_db.py all $O/all; $Z compressca all --delete-ca; rm -f all.tier0_fp16; $Z diag-index all --diag-d 256 --diag-bits 1; }
S=/dev/shm/zerop_master/zcur/scope40; G=/home/noahh/zerop/research/atlas/guarded_run.py
for k in 1000 10000; do for m in on off; do for d in scope afdb; do X=$S; [ $d = afdb ] && X=$O/all
  $P $G ${1:-1} $L/v2dev_${d}_${m}_$k.log $Z search q $X --gpu 0 --stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $X.diag_d256_b1.diagidx --rescore3d $m --topk $k --max-out $k -o ${d}_${m}_$k.tsv --timing-json ${d}_${m}_$k.json; done; done; done; ls -la $O; echo finished
