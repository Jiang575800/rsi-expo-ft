#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
work="$HOME/.codex/rsi-results/g30v1"
test ! -e "$work/done.json" || exit 0
mkdir -p "$work"
# 将只读依赖与本轮客户端封装到后台任务目录，不依赖桌面权限。
python3 -B - <<'PY'
from teacher import WORK,OLD,HERE,_atomic
from score import CONTROLS
import os
for source in [HERE/x for x in ['teacher.py','bridge.py','score.py','baseline.csv']]+[OLD/x for x in ['curl_sol.py','deploy_local.py','sparse.py','cloud_sol.py']]+[OLD.parent/'在线引导复核-20261220'/x for x in ['online_sol.py','sol_transport.py']]+[CONTROLS]:
    _atomic(WORK/'client'/source.relative_to(HERE.parent),source.read_bytes())
PY
launchctl submit -l local.experiments.rsi.g30v1 -o "$work/client.log" -e "$work/client.err" -- /usr/bin/env "PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" /opt/homebrew/opt/python@3.12/bin/python3.12 -B -u "$work/client/$(basename "$PWD")/bridge.py"
