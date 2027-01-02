#!/bin/bash
# Held-out test with the settings of FROZEN_2027-01-02.md. GPU 7 and CPU. usage: l20_test.sh THREADS
set -e; cd "$(dirname "$0")"; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4; D=/dev/shm/zerop_master/dev; B=$D/big; R=$D/test; mkdir -p $R/pdb; PY=/home/noahh/programs/miniconda3/envs/boltz2/bin/python; E=/home/noahh/frontier_testbed/env/bin/python; Z=/home/noahh/zerop_v2/.venv/bin/zerop; C=$D/l0/v_big.pt
for s in q300 test; do [ -s $R/$s.prof ] || { QNAMES=$s.names $PY -W ignore l10_scale.py prof $C 6 6 $R/$s.p; mv $R/$s.p $R/$s.prof; }; done
$E - <<'P'
import numpy as np
D="/dev/shm/zerop_master/dev/"; r=sorted((int(i),n) for i,n in np.load(D+"big/rows.npy",allow_pickle=True)); g={n:i for i,n in r}; p={n:k for k,(_,n) in enumerate(r)}; Q=[l.strip() for l in open(D+"q300.names")]; np.array([g[q] for q in Q],"<u4").tofile(D+"test/q300.rows"); T=[l.strip() for l in open(D+"test.names")]; np.array([p[q] for q in T],"<u4").tofile(D+"test/test.rows"); a=np.zeros((len(T),len(r)),[("i","<u4"),("s","<f4")]); a["i"]=np.arange(len(r)); a.tofile(D+"test/all.out")
P
( $D/lscan2 $B/v_big.u8 $B/db.off $R/q300.prof 10000 $R/q300.out $B/pair.u16; $D/laln $B/v_big.u8 $B/pair.u16 $B/db.off $B/ca $R/q300.prof $R/q300.rows $R/q300.out 10000 $R/q300.laln $1 4 60 8 )
( while read n; do ln -sf /home/noahh/frontier_testbed/data/scop/pdb/$n $R/pdb/$n.pdb; done < $D/test.names; cd $R; [ -s tq.meta ] || $Z createdb pdb -o tq --workers 8 | tail -1; S=/dev/shm/zerop_master/zcur/scope40
  TMPDIR=$R OMP_NUM_THREADS=8 $Z search tq $S --gpu 0 --stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index $S.diag_d256_b1.diagidx --rescore3d on --topk 10000 --max-out 10000 -o v2_test.part --timing-json v2_test.json > v2_test.log 2>&1; mv v2_test.part v2_test.tsv ) &
$D/laln $B/s40.v_big.u8 $B/s40.u16 $B/s40.off $B/s40.ca $R/test.prof $R/test.rows $R/all.out 11211 $R/test.laln $1 4 60 8; wait; echo "test searches finished"
