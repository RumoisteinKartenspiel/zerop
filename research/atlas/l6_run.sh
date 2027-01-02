#!/bin/bash
# after l4 select: alignments of the AFDB pairs (two parts), arrays, training with AFDB pairs on GPU 7, test on 200 validation queries. usage: l6_run.sh STEPS
set -eu; cd "$(dirname "$0")"; A=/home/noahh/frontier_testbed/atlas/logs; D=/dev/shm/zerop_master/dev/l0; E=/home/noahh/frontier_testbed/env/bin/python; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python; export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
until grep -q "removed proteins" $A/l4.log; do pgrep -f l4_afdb_pairs.py > /dev/null || { echo "selection failed"; exit 1; }; sleep 5; done; cat $A/l4.log
$E l5_af_data.py & for i in 0 1 2 3; do nice -n 3 $E l4_afdb_pairs.py align $i 4 16 & done; wait; wc -l $D/afpairs.*.tsv | tail -1
CUDA_VISIBLE_DEVICES=7 $PY -W ignore l2_train.py $D/af.pt $1 af; CUDA_VISIBLE_DEVICES=7 $PY -W ignore l3_eval.py $D/af.pt 200
