# TIMEOUT: 3600
# Table 6 with the frozen tool (WCCN default, engine v6, final-z3): isotonic P(TP | score/sqrt(min L)) fitted on SCOPe40
# DEV-fold queries only, checked on TEST and held-out CATH (calib2.py), modes fast / default / sensitive (K 500/1000/2000).
cd /home/noahh/frontier_testbed/zerop_master/phase6; P=/home/noahh/frontier_testbed/env/bin/python; export OMP_NUM_THREADS=4 TMPDIR=/dev/shm/zerop_master/tmp
for x in fast:500 default:1000 sensitive:2000; do m=${x%%:*}; k=${x#*:}
  [ -s calib3_wccn_$m.json ] || nice -n 10 $P calib2.py /dev/shm/zerop_master/runs/toolw_$m.tsv /dev/shm/zerop_master/h_cath/runs/fe6_cath_k${k}_wccn_cs0.5_g35_tmf_fz.tsv calib3_wccn_$m || exit 1
done
