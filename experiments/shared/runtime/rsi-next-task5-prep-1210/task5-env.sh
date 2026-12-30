#!/bin/bash
set -euo pipefail
umask 077
cd /trisol/output/rsi-next-task5-prep-1210
base=/trisol/output/rsi-task2-sol-1209
export PATH="$base/runtime/env/bin:$PATH"
export LD_LIBRARY_PATH="$base/runtime/egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$base/runtime/nvidia-user/10_nvidia.json"
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
export LIBERO_CONFIG_PATH="$base/runtime/libero-config" OPENPI_DATA_HOME="$base/assets/openpi-cache"
export PYTHONPATH="$base/runtime/cv2-headless:$base/code:$base/assets/libero:$base/assets/openpi/src:$base/assets/openpi/packages/openpi-client/src:$base/assets/lerobot"
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
export PYNPUT_BACKEND=dummy MPLBACKEND=Agg WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export RSI_TEACHER_MODEL=gpt-6.2-astra RSI_TEACHER_TRANSPORT=platform_proxy
export RSI_TEACHER_PROXY=http://127.0.0.1:38149 RSI_TEACHER_BUDGET="$PWD/teacher/budget.jsonl"
unset RSI_TEACHER_QUEUE RSI_TEACHER_API_KEY OPENAI_API_KEY SOL_SUPPLEMENT SOL_REVIEW
exec python -u "$@"