# TIMEOUT: 25200
# Two truths at 7.5 M (all entries): waits up to 6 h for chunks 1-14, then truth5M_eval.py ... all. CPU only.
W=/home/noahh/frontier_testbed/zerop_master; export TMPDIR=/dev/shm/zerop_master/tmp OMP_NUM_THREADS=4; cd $W/phase1
for i in $(seq 720); do n=0; for c in $(seq 14); do [ -s truth5M/chunk$c.tm04.tsv ] && n=$((n+1)); done; [ $n -eq 14 ] && break; sleep 30; done
nice -n 10 /home/noahh/frontier_testbed/env/bin/python truth5M_eval.py truth/two_truths_75M.json all > truth/two_truths_75M.log 2>&1
