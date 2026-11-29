#!/usr/bin/env bash
set -euo pipefail
v2=/trisol/output/rsi-black-bowl-v2-1129
prior=/trisol/output/rsi-original40-1128
source "$prior/tools/env.sh"
cd "$prior/src"
mkdir -p "$v2/logs"
for seed in 142 242 342; do
    pids=()
    for gpu in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_MEM_FRACTION=0.64 "$UV_PROJECT_ENVIRONMENT/bin/python" -u "$prior/tools/screen_sft.py" \
            --manifest "$v2/task.json" --params /tmp/p0-screen1126/orbax/params --assets /tmp/p0-screen1126/orbax/assets \
            --asset-id physical-intelligence/libero --output "$v2/sft/$seed" --seed "$seed" --shards 4 --shard "$gpu" \
            >>"$v2/logs/sft-$seed-$gpu.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( ! failed )) || exit 1
done
