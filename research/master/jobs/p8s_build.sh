#!/bin/bash
# build the 0.5 M AFDB expanded DB + Stage-1 inputs on the RAM disk once (lock: several lanes may need it at the same time)
S=/dev/shm/zerop_master/p8s_500000
[ -s $S/afdb.meta ] && [ -s $S/x.q.f16 ] && exit 0
exec flock /dev/shm/zerop_master/p8s_500000.lock env CUDA_PATH=/usr SE_BUILD_ONLY=1 /home/noahh/frontier_testbed/env/bin/python /home/noahh/frontier_testbed/zerop_master/phase8/scale_engine.py 500000
