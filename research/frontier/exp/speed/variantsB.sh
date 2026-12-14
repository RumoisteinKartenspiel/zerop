#!/bin/bash
# Part B accuracy variants: score the stock r3d0 shortlists (2,000 subset x 1,000) with each kernel/codebook, evaluate.
export TMPDIR=$TESTBED/tmp/speed OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd $TESTBED/exp/speed
P=../../baseline/sub_r3d0.tsv; D=data
run() { # tag kernel note [env...]
  tag=$1; k=$2; note=$3; shift 3
  env "$@" nice -n 19 src/cpk score $P runs/$tag.tsv $k 1 2>> logs/variantsB.log && nice -n 19 ../../venv/bin/python evalB.py $tag runs/$tag.tsv "$note" | head -1
}
run code16_K256unit code16 "unit (normalised) centroids" CPK_CENT=$D/cent_K256_unit.f32
run code16_K256mean_nobias code16 "mean centroids, no comp-bias" CPK_NOBIAS=1
run code8_s0.476 code8 "8-bit s8=0.476 (ge=1,go=10), 16-bit fallback" CPK_S8=0.476
run code8_s0.952 code8 "8-bit s8=0.952 (ge=2,go=20), 16-bit fallback" CPK_S8=0.952
run code8_s1.905 code8 "8-bit s8=1.905 (ge=4,go=40), 16-bit fallback" CPK_S8=1.905
run code16j_K256mean_aaexp code16j "structure codes only, aa term = E[B62|code] (1 B/res total)" CPK_AAEXP=1
run code16j_joint_w1 code16j "joint desc+aa kmeans w=1 (code determines aa), 1 B/res total" CPK_AAEXP=1 CPK_CODES=$D/codes_joint_w1.u8 CPK_CENT=$D/cent_joint_w1_mean.f32
run code16j_joint_w0.5 code16j "joint desc+aa kmeans w=0.5, 1 B/res total" CPK_AAEXP=1 CPK_CODES=$D/codes_joint_w0.5.u8 CPK_CENT=$D/cent_joint_w0.5_mean.f32
