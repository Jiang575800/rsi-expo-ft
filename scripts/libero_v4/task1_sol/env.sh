#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$PWD
cd "$root/${RSI_CODE:-code}"
src=${RSI_RUNTIME_ROOT:?请设置包含 runtime 和 sources 的资源根目录}
runtime=$src/runtime
op=$src/sources/code/expo_ft/agents/vla/openpi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2,3,4,5 EXPO_FSDP_DEVICES=5 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform JAX_ENABLE_COMPILATION_CACHE=false LD_PRELOAD=$runtime/compat/nccl-2.32.6/libnccl.so.2
export PYNPUT_BACKEND=dummy MPLBACKEND=Agg WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json LIBERO_CONFIG_PATH=$src/libero-config OPENPI_DATA_HOME=$runtime/openpi-cache PATH="$runtime/env/bin:$PATH" PYTHONPATH="$PWD:$op/src:$op/packages/openpi-client/src:$src/sources/pro"
export RSI_TEACHER_MODEL=gpt-6.2-astra RSI_TEACHER_TRANSPORT=platform_proxy RSI_TEACHER_PROXY="${RSI_TEACHER_PROXY:-http://127.0.0.1:7890}" RSI_TEACHER_BUDGET="${RSI_TEACHER_BUDGET:?请指定已有的共享教师账本}"
export TMPDIR=$root/tmp XDG_CACHE_HOME=$root/xdg HF_HOME=$root/hf OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME"
unset RSI_TEACHER_QUEUE RSI_TEACHER_ENDPOINT OPENAI_API_KEY RSI_TEACHER_API_KEY SOL_REVIEW SOL_SUPPLEMENT
exec "$runtime/env/bin/python" -Bu "$@"
