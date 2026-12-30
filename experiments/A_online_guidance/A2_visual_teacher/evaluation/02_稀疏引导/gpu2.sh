#!/bin/bash
set -euo pipefail
umask 077
root=/trisol/output/rsi-guide-single-1221
base=/trisol/output/rsi-task2-sol-1209
cd "$(dirname "$0")"
exec 7>>"$root/gpu2.lock"
flock -n 7 || exit 70
gpu=2
uuid="$(nvidia-smi --id=2 --query-gpu=uuid --format=csv,noheader)"
[[ "$uuid" == __RSI_GPU_2__ ]] || exit 71
[[ -z "$(nvidia-smi --id=2 --query-compute-apps=pid --format=csv,noheader)" ]] || exit 72
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu EXPO_FSDP_DEVICES=1
export PATH="$base/runtime/env/bin:$PATH"
export LD_LIBRARY_PATH="$base/runtime/egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$base/runtime/nvidia-user/10_nvidia.json"
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export GUIDE_ROOT="$root" GUIDE_OUTPUT="$root/$1"
mkdir -p "$GUIDE_OUTPUT"
export RSI_RENDER_REPORT="$GUIDE_OUTPUT/渲染回执.json"
shift
echo "GPU$gpu $uuid start $(date -u)"
exec "$base/runtime/env/bin/python" -B -u "$@"
