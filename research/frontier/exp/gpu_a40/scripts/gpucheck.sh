#!/bin/bash
# prints status of physical GPU $GPU (default 6); exit 0 if free per etiquette (util<=20%, other procs <=2GB)
G=${GPU:-6}
nvidia-smi -i $G --query-gpu=memory.used,utilization.gpu --format=csv,noheader
u=$(nvidia-smi -i $G --query-gpu=utilization.gpu --format=csv,noheader,nounits)
m=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); m=${m:-0}
[ "$u" -le 20 ] && [ "$m" -le 2048 ]
