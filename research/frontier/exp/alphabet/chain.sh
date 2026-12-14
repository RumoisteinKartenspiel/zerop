#!/bin/bash
# wait for main curve to finish, then phase 2
while pgrep -f run_main.sh >/dev/null; do read -t 30 < /dev/zero 2>/dev/null || true; done
./run_phase2.sh > phase2.log 2>&1
