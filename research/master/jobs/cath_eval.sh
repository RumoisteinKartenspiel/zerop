#!/bin/bash
# evaluate our CATH runs (q1000; exclusive/inclusive, topology-cluster bootstrap; paired vs 0p exhaustive reference)
H=/home/noahh/frontier_testbed/zerop_master/h_cath; R=/home/noahh/frontier_testbed/zerop_master/phase2/cath_runs
REF=/dev/shm/zerop_master/h_cath/runs/gpu_dense_r3d_aa14.tsv
for f in /dev/shm/zerop_master/h_cath/runs/fe3_cath_*.tsv; do
  t=$(basename $f .tsv); [ -s $R/eval_$t.json ] && continue
  ref=""; [ -s $REF ] && ref="--ref $REF"
  /home/noahh/frontier_testbed/env/bin/python -I $H/scripts/zeval.py $f --json $R/eval_$t.json.tmp $ref > $R/eval_$t.log 2>&1 && mv $R/eval_$t.json.tmp $R/eval_$t.json
done
