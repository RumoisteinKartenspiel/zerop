#!/bin/bash
# evaluate all run records that have hit TSVs but no fold-split evaluation yet (rerunnable)
/home/noahh/frontier_testbed/env/bin/python /home/noahh/frontier_testbed/zerop_master/bin/zeval_runs.py /home/noahh/frontier_testbed/zerop_master/phase0/runs /home/noahh/frontier_testbed/zerop_master/phase2/runs
