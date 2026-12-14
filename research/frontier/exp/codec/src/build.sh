#!/bin/sh
cd "$(dirname "$0")" && PATH=/usr/bin:/bin g++ -O3 -march=x86-64-v3 -fopenmp -std=c++17 -Wall -Wno-misleading-indentation -I../../../inc sphc.cpp /usr/lib/x86_64-linux-gnu/libzstd.so.1 -o sphc
