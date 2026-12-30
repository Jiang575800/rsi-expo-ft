#!/usr/bin/env bash
set -eu
umask 077
cd /trisol/output/rsi-task5-branches-1216
for i in 0 1 2; do
    test -S "/tmp/rsi-branches-1216/$i.sock"
    grep -q '^OK ' "pilot$i.log"
done
for w in $(seq "${1:-0}" "${2:-14}"); do
    nohup setsid bash start.sh "$((w%3))" branch.py "$w" 15 >> "w$w.log" 2>&1 </dev/null &
    echo "$!" >"w$w.pid"
done
date
