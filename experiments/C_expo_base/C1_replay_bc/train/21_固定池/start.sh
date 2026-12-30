#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /trisol/output/rsi-next-task5-prep-1210
export CUDA_VISIBLE_DEVICES=0,1,2 EXPO_FSDP_DEVICES=3 MUJOCO_EGL_DEVICE_ID=2
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
exec bash task5-env.sh /trisol/output/rsi-task5-fixed-1216/controller.py "$@"
