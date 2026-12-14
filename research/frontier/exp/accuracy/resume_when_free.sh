#!/bin/bash
# resume the paused analysis once the 1-thread topk-2000 run has finished (keeps us at <=4 threads)
while pgrep -f 'topk 2000' > /dev/null; do sleep 20; done
kill -CONT 2375398 2375395
echo resumed
