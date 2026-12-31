#!/bin/bash
set -eu
umask 077
cd /trisol/output/rsi-task5-q72-1217
exec 9>>q72.outer.lock
flock -n 9 || exit 0
while [ ! -e STOP ] && [ "$(date +%s)" -lt 1797773291 ]; do
 python3 -Bu q72.py 9>&- || sleep 20
 sleep 10
done
