#!/bin/bash
# centroids, then the 7.5 M database in two halves on two borrowed GPUs. usage: l9_encode_all.sh CODE.pt GPU GPU
cd "$(dirname "$0")"; L=/home/noahh/frontier_testbed/atlas/logs; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python; E=/home/noahh/frontier_testbed/env/bin/python; n=$(basename $1 .pt)
$E guarded_run.py $2 $L/enc_$n.c.log $PY -W ignore l8_encode.py $1 cent; $E guarded_run.py $2 $L/enc_$n.0.log $PY -W ignore l8_encode.py $1 0 2 & $E guarded_run.py $3 $L/enc_$n.1.log $PY -W ignore l8_encode.py $1 1 2 & wait
