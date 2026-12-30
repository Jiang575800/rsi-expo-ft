#!/bin/bash
set -euo pipefail
umask 077
export R=/trisol/output/rsi-expo5-1226
B=/trisol/output/rsi-task2-sol-1209
export PATH="$B/runtime/env/bin:$PATH"
export LD_LIBRARY_PATH="$B/runtime/egl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$B/runtime/nvidia-user/10_nvidia.json"
export LIBERO_CONFIG_PATH="$B/runtime/libero-config" OPENPI_DATA_HOME="$B/assets/openpi-cache"
export PYTHONPATH="$B/runtime/cv2-headless:$R/code:$B/assets/libero:$B/assets/openpi/src:$B/assets/openpi/packages/openpi-client/src:$B/assets/lerobot:$R"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 EXPO_FSDP_DEVICES=2
export MUJOCO_EGL_DEVICE_ID=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl PYNPUT_BACKEND=dummy
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=false
export MPLBACKEND=Agg WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RSI_RENDER_REPORT="$R/egl.json"
exec "$B/runtime/env/bin/python" -B -u "$@"
