#!/bin/bash
# Ablation on the test queries (not used for any choice): everything as frozen, but without the learned letters (3Di + amino acids only, weights 4 and 4 as in the development comparison, gaps 40 + 5). GPU 7. usage: l23_ablation.sh THREADS
set -e; cd "$(dirname "$0")"; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 WL=0; D=/dev/shm/zerop_master/dev; B=$D/big; R=$D/test; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python; C=$D/l0/v_big.pt
for s in q300 test; do QNAMES=$s.names $PY -W ignore l10_scale.py prof $C 4 4 $R/$s.wl0.prof; done
$D/lscan2 $B/v_big.u8 $B/db.off $R/q300.wl0.prof 10000 $R/q300.wl0.out $B/pair.u16; $D/laln $B/v_big.u8 $B/pair.u16 $B/db.off $B/ca $R/q300.wl0.prof $R/q300.rows $R/q300.wl0.out 10000 $R/q300.wl0.laln $1 0 40 5
$D/laln $B/s40.v_big.u8 $B/s40.u16 $B/s40.off $B/s40.ca $R/test.wl0.prof $R/test.rows $R/all.out 11211 $R/test.wl0.laln $1 0 40 5; echo "ablation finished"
