# TIMEOUT: 7200
# 5 M structure truth, chunk 1 of 9 (see phase1/truth5M_chunk.py); independent of every other job
export TMPDIR=/dev/shm/zerop_master/tmp CUDA_PATH=/usr
nice -n 10 /home/noahh/frontier_testbed/env/bin/python /home/noahh/frontier_testbed/zerop_master/phase1/truth5M_chunk.py 1
