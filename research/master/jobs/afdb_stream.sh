#!/bin/bash
# TIMEOUT: 36000
# AFDB50 sample stream: wait for a running stream to finish; if it died or never ran, (re)run it from scratch.
A=/home/noahh/frontier_testbed/zerop_master/phase0/afdb; D=/home/noahh/frontier_testbed/data/afdb50_sample
cd $A
while pgrep -f "tarsample $D/fsdb" > /dev/null; do sleep 60; done
if grep -q "^EXIT 0" tarsample.log 2>/dev/null && grep -q "^DONE" tarsample.log; then echo "stream complete"; exit 0; fi
echo "stream not complete: redo"; ts=$(date +%s); mv tarsample.log tarsample_failed_$ts.log 2>/dev/null; mv feed.log feed_failed_$ts.log 2>/dev/null
rm -rf $D/fsdb $D/raw_tmp /dev/shm/zerop_master/dlchunks
./feed.sh https://foldseek.steineggerlab.workers.dev/afdb50.tar.gz 122562996011 1000000000 /dev/shm/zerop_master/dlchunks 2>feed.log \
  | gzip -dc | ./tarsample $D/fsdb $D/raw_tmp 0.06 $D/clusters/reps_v3v6.acc 2> tarsample.log
rc=$?; echo "EXIT $rc" >> tarsample.log; exit $rc
