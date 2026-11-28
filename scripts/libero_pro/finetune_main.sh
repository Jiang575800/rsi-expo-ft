#!/usr/bin/env bash
# 用同一个标准 pi05_libero 配置创建联合训练数据、统计量与检查点。
set -euo pipefail
if (( $# < 3 )); then
  echo "用法: bash scripts/libero_pro/finetune_main.sh 清单 repo_id 实验名 [OpenPI train.py 参数…]" >&2
  exit 2
fi
manifest=$1
repo_id=$2
exp_name=$3
shift 3
root=$(cd "$(dirname "$0")/../.." && pwd)
# 清单路径相对调用目录，其内部 demo_path 相对清单。
manifest=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$manifest")
cd "$root"
openpi=expo_ft/agents/vla/openpi
uv run python -m scripts.libero_pro.prepare_sft --manifest "$manifest" --repo-id "$repo_id"
if [[ ! -s "assets/pi05_libero/$repo_id/norm_stats.json" ]]; then
  uv run "$openpi/scripts/compute_norm_stats.py" --config-name pi05_libero --repo-id "$repo_id"
fi
uv run "$openpi/scripts/train.py" pi05_libero --data.repo_id="$repo_id" --data.assets.asset_id="$repo_id" \
    --exp-name="$exp_name" "$@"
