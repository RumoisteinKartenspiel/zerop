# TIMEOUT: 3600
# Stage-1 scan time at 7.5 M measured (replaces the interpolated 0.25 ms/query in the curve): fp16 768-D summed vectors on
# the device, GEMM-only and threshold selection, batches 64 / 512 / 2048. Borrowed A40 (GPU recorded).
cd /home/noahh/frontier_testbed/zerop_master/phase3; nvidia-smi --query-gpu=index,name,uuid,memory.used --format=csv > s1_scan_timing_75M.gpu.csv; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> s1_scan_timing_75M.gpu.csv
OMP_NUM_THREADS=8 TMPDIR=/dev/shm/zerop_master/tmp /home/noahh/frontier_testbed/env/bin/python s1_scan_timing75.py
