#!/bin/bash
# builds zresc (CPU) and zresc_gpu (GPU decode)
set -e; cd "$(dirname "$0")"; export PATH=/usr/bin:/bin; E=/home/noahh/frontier_testbed/env; F="-O3 -march=native -ffast-math -std=c++17 -fopenmp -I$E/include"; L="-L$E/lib -Wl,-rpath,$E/lib -lzstd"
g++-12 $F zresc.cpp -o zresc.new $L && mv zresc.new zresc
nvcc -O3 -arch=sm_86 -ccbin /usr/bin/g++-12 -std=c++17 -c zdec.cu -o zdec.o
g++-12 $F -DZRESC_CUDA zresc.cpp zdec.o -o zresc_gpu.new $L -L/usr/lib/x86_64-linux-gnu -lcudart_static -lpthread -ldl -lrt && mv zresc_gpu.new zresc_gpu
