#!/bin/bash
# prints status; exit 0 if GPU is free per etiquette (other procs <=2GB each, util<=20%)
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
m=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tail -1); m=${m:-0}
[ "$u" -le 20 ] && [ "$m" -le 2048 ]
