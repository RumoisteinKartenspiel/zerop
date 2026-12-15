#!/bin/bash
# (re)create phase-2 Stage-1 input files on the RAM disk if missing (DEV-fitted 3Di model -> extra block / cand lists)
P=/home/noahh/frontier_testbed/env/bin/python; W=/home/noahh/frontier_testbed/zerop_master; S=/dev/shm/zerop_master
mkdir -p $S/p2 $S/p1
[ -s $S/p1/z3model.npz ] || cp $W/phase1/z3model_dev.npz $S/p1/z3model.npz
for w in 0.5 1.0; do [ -s $S/p2/s1x_w$w.t.f16 ] || $P $W/phase2/make_s1x.py $S/p2/s1x_w$w $w; done
[ -s $S/p2/cands_sum0.5_k1000.tsv ] || OMP_NUM_THREADS=16 $P $W/phase2/make_cands.py $S/p2/cands_sum0.5_k1000.tsv 1000 0.5
for k in 50 200; do [ -s $S/p2/rt_w0.5_k$k.f32 ] || OMP_NUM_THREADS=16 $P $W/phase2/make_bias.py $S/p2/rt_w0.5_k$k.f32 0.5 $k; done
[ -s $S/p2/rt_w0_k50.f32 ] || OMP_NUM_THREADS=16 $P $W/phase2/make_bias.py $S/p2/rt_w0_k50.f32 0 50
[ -s $S/p2/cath_rt_w0.5_k50.f32 ] || OMP_NUM_THREADS=16 $P $W/phase2/make_cath_inputs.py $S/p2 0.5
[ -s $S/p2/rt_w1.0_k50.f32 ] || OMP_NUM_THREADS=16 $P $W/phase2/make_bias.py $S/p2/rt_w1.0_k50.f32 1.0 50
