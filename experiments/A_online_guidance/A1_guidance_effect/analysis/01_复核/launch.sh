#!/usr/bin/env bash
# 只在分配完成的独占时段由现有执行器调用。一次一个阶段，不分配机器，不排队。
set -euo pipefail
stage="${1:-}"
case "$stage" in
  panel|smoke|locked|all-142|all-242|budget-342|budget-442|budget-542) ;;
  *) echo '指定单一阶段 panel / smoke / locked / all-142 / all-242 / budget-342 / budget-442 / budget-542' >&2; exit 2 ;;
esac
[[ $# -eq 1 ]] || exit 2
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root=/trisol/output/rsi-task1-sol-low-1220
base=/trisol/output/rsi-task2-sol-1209
code=/trisol/output/rsi-next-task5-prep-1210/mixed-sft-holdout-30/code
export GUIDE_ORIGINAL=/trisol/output/rsi-task1-zero-api-1213 GUIDE_STAGE="$stage"
export GUIDE_MANIFEST=/trisol/output/rsi-holdout-1212/task1.json
[[ -x "$base/runtime/env/bin/python" && ( "$stage" == panel || ( -f "$GUIDE_MANIFEST" && -d "$code" ) ) ]] ||
  { echo "当前环境缺少已核对的任务 1 资产" >&2; exit 3; }
cd "$here"
sha256sum -c 相同版本.sha256
mkdir -p "$root"
exec 9>>"$root/独占.lock"
flock -n 9 || { echo '本实验已有进程' >&2; exit 4; }
[[ -n "${RSI_TEACHER_API_KEY:-}" || -n "${OPENAI_API_KEY:-}" ]] ||
  { echo '缺少执行环境注入的教师凭据' >&2; exit 3; }
if [[ "$stage" != panel ]]; then
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  [[ -z "$busy" ]] || { echo 'GPU 已有计算进程，退出' >&2; exit 5; }
  [[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -eq 3 ]] ||
    { echo '需在原三卡环境运行' >&2; exit 6; }
fi
job="$root/$stage"
mkdir "$job" || { echo '已有同名阶段，请先复核回执' >&2; exit 7; }
export GUIDE_OUTPUT="$job/证据"
if [[ "$stage" == panel ]]; then
  exec "$base/runtime/env/bin/python" -B -u "$here/run_probe.py" --panel
fi
export PATH="$base/runtime/env/bin:$PATH"
export LD_LIBRARY_PATH="$base/runtime/egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$base/runtime/nvidia-user/10_nvidia.json"
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=2
export LIBERO_CONFIG_PATH="$base/runtime/libero-config" OPENPI_DATA_HOME="$base/assets/openpi-cache"
export PYTHONPATH="$base/runtime/cv2-headless:$code:$base/assets/libero:$base/assets/openpi/src:$base/assets/openpi/packages/openpi-client/src:$base/assets/lerobot"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 EXPO_FSDP_DEVICES=3 JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
export PYNPUT_BACKEND=dummy MPLBACKEND=Agg WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export RSI_RENDER_REPORT="$job/渲染回执.json"
cd "$code"
exec "$base/runtime/env/bin/python" -B -u "$here/run_probe.py" \
  "--run_name=guide_$stage" --config_task=configs/task/libero_pro.py --config=configs/model/expo_ft_libero_v4_config.py \
  --libero_experiment_v4 --seed=42 --fsdp_devices=3 --num_data=30 --libero_manifest="$GUIDE_MANIFEST" \
  --output_dir="$job/runs" --num_updates=0 --libero_update_budget=0 --num_batch=1 --replan_steps=5 \
  --max_steps=10000 --update_type=episode --step_interval=40 --warmup_complete_episodes=10 --timeout_target=terminal_zero \
  --batch_size=65 --utd_ratio=20 --sub_batch_size=15 --lambda_sub=1.0 --checkpoint_interval=5200 \
  --config.td_candidate_mode=filtered_seed --config.filter_N=8 --config.filter_num_qs=2 --config.filter_temperature=0.0 \
  --config.filter_n_edit=8 --config.filter_add_delayed_obs=False \
  --config.pi05_weight_loader_path=/trisol/output/rsi-holdout-1212/task1-transfer/params \
  --config.pi05_assets_dir=/trisol/output/rsi-task2-sol-1209/assets/official/assets \
  --config.pi05_asset_id=physical-intelligence/libero --config.pi05_actor_warmup_steps=0 \
  --libero_sft_only --libero_eval_episodes=30 --libero_sft_holdout
