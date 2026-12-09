#!/bin/bash
umask 077
set -eu
cd "$(dirname "$0")"
exec 8>gpu.lock
flock -n 8
echo $$;date
bash env.sh ../prepare.py
bash env.sh ../baseline.py
test -s runs/baseline/evaluation.json
date
touch baseline.ok
