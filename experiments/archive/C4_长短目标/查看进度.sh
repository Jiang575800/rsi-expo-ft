#!/bin/bash
# 在已登录 bohr 的电脑上查询当前阶段。不会启动或修改作业。
set -euo pipefail
bohr trisol train exec __RSI_JOB_PRIMARY__ --team __RSI_TEAM_PRIMARY__ -- python3 -B /trisol/output/rsi-expo5-1226/status5.py
