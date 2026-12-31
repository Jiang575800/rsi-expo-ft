#!/usr/bin/env bash
set -eu
cd /trisol/output/rsi-task5-branches-1216
for tick in $(seq 1 180); do
    count=$(find pairs -name '*.json'|wc -l)
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits | sed "s/^/$count, /"
    if [ "$count" -ge 642 ] || [ -e monitor.stop ]; then break; fi
    sleep 10
done
