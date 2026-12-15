# TIMEOUT: 7200
# phase 3: Stage-1 scan time at 55 M entries measured (5 M AFDB vectors replicated 11x): bits512 and 128-D on the device,
# full fp16 768-D streamed from host RAM. GPU 6 alone (timing job).
cd /home/noahh/frontier_testbed/zerop_master/phase3 && OMP_NUM_THREADS=8 /home/noahh/frontier_testbed/env/bin/python s1_scan_54M.py
