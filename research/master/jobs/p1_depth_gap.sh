# TIMEOUT: 3600
cd /home/noahh/frontier_testbed/zerop_master/phase1; export OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
nice -n 10 /home/noahh/frontier_testbed/env/bin/python depth_gap.py truth/depth_gap.json > truth/depth_gap.log 2>&1
