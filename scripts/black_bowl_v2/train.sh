#!/usr/bin/env bash
set -euo pipefail
arm=$1
shift
[[ "$arm" == baseline || "$arm" == both ]]
v2=/trisol/output/rsi-black-bowl-v2-1129
source /trisol/output/rsi-original40-1128/tools/env.sh
cd "$v2/src"
export PYTHONPATH="$v2/src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3 EXPO_FSDP_DEVICES=4 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export EXPO_LIBERO_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python" PYTHONUNBUFFERED=1
export RSI_TEACHER_QUEUE="$v2/teacher-queue" RSI_TEACHER_REMOTE_QUEUE="$v2/teacher-queue"
export RSI_TEACHER_MODEL=gpt-6.2-astra RSI_TEACHER_MENU_DIR="$v2/menus"
exec /opt/conda/bin/python3 "$v2/resilient_train.py" "$v2" "$arm" bash scripts/libero_pro/run_joint.sh "$arm" "$v2/task.json" /tmp/p0-screen1126/orbax/params \
    /tmp/p0-screen1126/orbax/assets physical-intelligence/libero "$v2/runs" \
    --max_steps=80000 --update_type=episode --step_interval=64 --num_updates=0 --libero_update_budget=0 \
    --checkpoint_interval=5000 --num_batch=4 --libero_selfcheck_episodes=20 \
    --libero_eval_episodes=30 --libero_eval_seeds=142,242,342 "$@"
