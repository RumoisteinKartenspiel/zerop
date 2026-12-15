#!/bin/bash
# GPU job queue; checks etiquette before each job (waits up to 20 min).
B=$TESTBED; cd $B; export TMPDIR=$B/tmp/gpu CUDA_VISIBLE_DEVICES=6 GPU=6
P=env/bin/python; R=exp/gpu/run.py
waitgpu(){ for i in $(seq 1 11); do exp/gpu/gpucheck.sh >/dev/null && return 0; echo "gpu busy $(date +%T): $(exp/gpu/gpucheck.sh | tr '\n' ' ')"; sleep 120; done; echo "GAVE UP"; exit 3; }
job(){ waitgpu; $P $R "$@" 2>&1 | cut -c1-600; }
for step in "$@"; do case $step in
 sub)  for r in 1 2 3; do job gpu_sub_r3d1_$r gpu sub --r3d 1 --eval $([ $r = 1 ] && echo 1 || echo 0); job gpu_sub_r3d0_$r gpu sub --r3d 0 --eval $([ $r = 1 ] && echo 1 || echo 0); done;;
 prof) job gpuprof_sub_r3d1 gpuprof sub --r3d 1; job gpuprof_sub_r3d1_tmf gpuprof sub --r3d 1 --tm-fast1;;
 all)  for r in 1 2 3; do job gpu_all_r3d1_$r gpu all --r3d 1 --eval $([ $r = 1 ] && echo 1 || echo 0); job gpu_all_r3d0_$r gpu all --r3d 0 --eval $([ $r = 1 ] && echo 1 || echo 0); done; job gpuprof_all_r3d1 gpuprof all --r3d 1 --eval 0;;
 k)    for k in 300 2000 5000; do for r in 1 2 3; do job gpu_sub_k${k}_r3d1_$r gpu sub --r3d 1 --topk $k --eval $([ $r = 1 ] && echo 1 || echo 0); done; job gpu_sub_k${k}_r3d0 gpu sub --r3d 0 --topk $k; done;
       for r in 1 2 3; do job gpu_sub_dense_r3d1_$r gpuprof sub --r3d 1 --dense --eval $([ $r = 1 ] && echo 1 || echo 0); done; job gpu_sub_dense_r3d0 gpu sub --r3d 0 --dense;;
esac; done
echo QUEUE DONE
