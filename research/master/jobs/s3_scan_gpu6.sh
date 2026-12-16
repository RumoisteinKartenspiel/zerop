# TIMEOUT: 14400
# NOSTEAL
# S3 (owner 2026-12-16, billion-scale): synthetic 64-byte sign-code scan, device shards 55 M / 220 M / 500 M and a 1 B
# host-streaming fallback, on this lane's GPU (phase1/s3_scan.py). 1 B on GPUs 6 + 7 = two 500 M shards in parallel.
cd /home/noahh/frontier_testbed/zerop_master/phase1; mkdir -p /home/noahh/frontier_testbed/zerop_master/e_review/scale
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=index,name,memory.used --format=csv > /home/noahh/frontier_testbed/zerop_master/e_review/scale/s3_gpu_$CUDA_VISIBLE_DEVICES.csv
free -g >> /home/noahh/frontier_testbed/zerop_master/e_review/scale/s3_gpu_$CUDA_VISIBLE_DEVICES.csv
CUDA_PATH=/usr /home/noahh/frontier_testbed/env/bin/python s3_scan.py /home/noahh/frontier_testbed/zerop_master/e_review/scale/s3_scan.json gpu$CUDA_VISIBLE_DEVICES || exit 1
exit 0
