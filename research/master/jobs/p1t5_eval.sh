# TIMEOUT: 25200
# Two truths at 5 M (truth5M_eval.py) once all nine chunk files exist (chunks run on x0-x3; waits up to 6 h, then fails so
# the gap is visible), and the 0.5 M two-truths table again (picks up the union lists written meanwhile). CPU only.
W=/home/noahh/frontier_testbed/zerop_master; P=/home/noahh/frontier_testbed/env/bin/python; export TMPDIR=/dev/shm/zerop_master/tmp OMP_NUM_THREADS=4
cd $W/phase1; nice -n 10 $P truth_eval.py truth/two_truths.json > truth/two_truths.log 2>&1 || exit 1
for i in $(seq 720); do [ $(ls truth5M/chunk*.tm04.tsv 2>/dev/null | wc -l) -eq 9 ] && break; sleep 30; done
nice -n 10 $P truth5M_eval.py truth/two_truths_5M.json > truth/two_truths_5M.log 2>&1 || exit 1
nice -n 10 $P truth_eval.py truth/two_truths.json > truth/two_truths.log 2>&1 || exit 1
