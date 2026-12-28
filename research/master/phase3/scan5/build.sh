#!/bin/bash
# builds FoldMason's MMseqs2-GPU scan (Foldseek string scan) unmodified (src0) and with 5 bits per residue (src)
H=/home/noahh/frontier_testbed/zerop_master/scratch/scan5; T=/home/noahh/frontier_testbed/foldfusion_master/tools; mkdir -p $H/cargo $H/tmp; export TMPDIR=$H/tmp PATH=/usr/bin:/bin:$T/conda/build/bin CARGO_HOME=$H/cargo
for s in src0 src; do rm -rf $H/$s/build; mkdir -p $H/$s/build && cd $H/$s/build && nice -n 19 $T/conda/build/bin/cmake -DCMAKE_BUILD_TYPE=Release -DHAVE_AVX2=1 -DENABLE_CUDA=1 -DCMAKE_CUDA_ARCHITECTURES=86-real -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc .. > $H/$s.cmake.log 2>&1 && nice -n 19 make -j12 > $H/$s.make.log 2>&1; echo "$s rc=$?"; done
