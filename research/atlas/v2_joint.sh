#!/bin/bash
# zerop (17 December build) on ONE database of 7.5 M AFDB structures + SCOPe40, as all other tools have it. v2_20_scale.sh and v2_dev.sh searched the two parts separately and merged them by score,
# which gives the 11,211 SCOPe domains a candidate quota of their own. Queries: val.names (development) and the 300 test queries (baseline only, same settings as before).
set -e; W=/home/noahh/frontier_testbed/zerop_master; Z=/home/noahh/zerop_v2/.venv/bin/zerop; P=/home/noahh/frontier_testbed/env/bin/python; L=/home/noahh/frontier_testbed/atlas/logs; O=/dev/shm/zerop_master/dev/v2; cd $O
export OMP_NUM_THREADS=32 NUMBA_NUM_THREADS=32 OPENBLAS_NUM_THREADS=8 TMPDIR=$O CUDA_VISIBLE_DEVICES=6; S=/dev/shm/zerop_master/zcur/scope40
[ -s joint.diag_d256_b1.diagidx ] || { $P - <<'E'
import sys; sys.path.insert(0, "/home/noahh/frontier_testbed/zerop_master/phase1"); import v2_afdb_db as V
V.build("all", "joint"); n, L = V.read_meta("joint"); m, K = V.read_meta("/dev/shm/zerop_master/zcur/scope40"); import numpy as np
for e in (".aa", ".ca"): open("joint" + e, "ab").write(open("/dev/shm/zerop_master/zcur/scope40" + e, "rb").read())
V.write_meta("joint", list(n) + list(m), np.r_[L, K]); import os; T = int(L.sum() + K.sum()); assert os.path.getsize("joint.aa") == T and os.path.getsize("joint.ca") == 12 * T; print("joint", len(n) + len(m), T)
E
rm -f joint.tier0_fp16; $Z compressca joint --delete-ca; $Z diag-index joint --diag-d 256 --diag-bits 1; }
run() { for k in 1000 10000; do $P /home/noahh/zerop/research/atlas/guarded_run.py $1 $L/v2j_$2_$k.log $Z search $3 joint --gpu 0 --stage1-mode diag --diag-d 256 --diag-bits 1 --diag-load-index joint.diag_d256_b1.diagidx --rescore3d on --topk $k --max-out $k -o joint_$2_$k.tsv --timing-json joint_$2_$k.json; done; }
run 1 dev q & run 2 test /home/noahh/frontier_testbed/ram_backup/zerop_master/v2/q300db & wait; echo finished
