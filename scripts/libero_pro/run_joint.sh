#!/usr/bin/env bash
# 每次运行一个实验组。各组使用同一份清单、权重和归一化统计。
set -euo pipefail
if (( $# < 6 )); then
    echo "用法: bash scripts/libero_pro/run_joint.sh sft|baseline|decision|hindsight|both 清单 SFT参数目录 统计量根目录 统计量ID 输出根目录 [训练参数…]" >&2
    exit 2
fi
arm=$1
manifest=$2
params=$3
assets=$4
asset_id=$5
output=$6
shift 6
case "$arm" in
    sft)       mode=(--libero_sft_only) ;;
    baseline)  mode=() ;;
    decision)  mode=(--decision_enabled) ;;
    hindsight) mode=(--hindsight_enabled) ;;
    both)      mode=(--decision_enabled --hindsight_enabled) ;;
    *) echo "未知实验组 $arm" >&2; exit 2 ;;
esac
# RSI_TEACHER_MODEL 选择拆分任务与事后标注使用的 Responses 模型。
# decision 和 both 组在线选指令时使用 Decisions 的 gpt-6-luna。
# 从作者仓库根目录启动。保持跨组菜单一致，初态和随机种子可配对。
export RSI_TEACHER_MENU_DIR="${RSI_TEACHER_MENU_DIR:-$output/menus}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
launcher=(uv run --no-sync python)
if [[ -n "${EXPO_LIBERO_PYTHON:-}" ]]; then
    launcher=("$EXPO_LIBERO_PYTHON")
fi
exec "${launcher[@]}" train_pi_robo.py \
    --config_task=configs/task/libero_pro.py --config=configs/model/expo_ft_libero_config.py \
    --libero_manifest="$manifest" --config.pi05_weight_loader_path="$params" \
    --config.pi05_assets_dir="$assets" --config.pi05_asset_id="$asset_id" --config.pi05_actor_warmup_steps=20 \
    --run_name="$arm" --output_dir="$output" --replan_steps=5 --seed=42 \
    --batch_size=8 --sub_batch_size=4 --utd_ratio=1 --fsdp_devices="${EXPO_FSDP_DEVICES:-1}" \
    --max_steps=10000 --update_type=step --step_interval=200 --num_updates=0 \
    --libero_update_budget=16 --num_batch=4 --lambda_sub=1 --libero_eval_episodes=10 \
    --checkpoint_model --checkpoint_buffer --checkpoint_interval=5200 "${mode[@]}" "$@"
