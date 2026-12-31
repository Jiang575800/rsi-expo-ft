#!/usr/bin/env bash
# 限时启动，训练控制器和巡检进程独立运行。
set -eu
umask 077
cd /trisol/output/rsi-task5-fixed-1216
mkdir -p 巡检记录
exec 9>>巡检记录/outer.lock
flock -n 9 || exit 0
end=$(python3 -B -c 'import controller;print(int(controller.END)+600)')
while (( $(date +%s) < end )); do
    if python3 -Bu server_watch.py 9>&- ; then exit 0; fi
    sleep 30
done
