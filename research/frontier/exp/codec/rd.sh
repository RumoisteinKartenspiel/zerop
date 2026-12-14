#!/bin/bash
# rd.sh TAG DELTA KAPPA BEAM [extra train args...]: train on even half, encode odd half (1 thread), print summary
export TMPDIR=$TESTBED/tmp/codec OMP_NUM_THREADS=4
cd "$(dirname "$0")"; SET=../../data/prep/set
TAG=$1; D=$2; K=$3; B=$4; shift 4
mkdir -p models out logs
nice -n 19 ./src/sphc train $SET models/$TAG.model --delta $D --kappa $K --half 0 --threads 4 "$@" > logs/$TAG.train.txt 2>&1
nice -n 19 ./src/sphc encode $SET models/$TAG.model out/$TAG.b$B.sphc --half 1 --beam $B --threads 1 > logs/$TAG.b$B.enc.txt
L=logs/$TAG.b$B.enc.txt
echo "$TAG b$B: $(grep -o 'tables [0-9]*' logs/$TAG.train.txt) | $(sed -n 3p $L | sed 's/ideal bits\/res: //') | $(sed -n 4p $L | sed 's/bond-vector err/berr/') | $(sed -n 1p $L | grep -o '[0-9]* res/s/thread')"
