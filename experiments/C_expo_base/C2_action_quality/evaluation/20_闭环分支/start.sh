#!/usr/bin/env bash
set -eu
umask 077
cd /trisol/output/rsi-next-task5-prep-1210
out=/trisol/output/rsi-task5-branches-1216
export CUDA_VISIBLE_DEVICES=$1 EXPO_FSDP_DEVICES=1 MUJOCO_EGL_DEVICE_ID=$1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export RSI_RENDER_REPORT="$out/egl-$1-$$.json"
shift
exec bash task5-env.sh "$out/$@"
