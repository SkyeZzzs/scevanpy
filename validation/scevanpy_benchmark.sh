#!/usr/bin/env bash
# ==============================================================================
# scevanpy 与原版 R SCEVAN (v1.0.3) 跨环境回归验收与性能测速总控脚本
# 本文件包含 步骤 9 - 步骤 10（承接 scevanpy_benchmark.r 步骤 1-4 与 scevanpy_benchmark.py 步骤 5-8）
# ==============================================================================

set -euo pipefail

# ==============================================================================
# 步骤 9：在 r45 环境中并行/后台运行原版 R SCEVAN 真值导出与基准测速（步骤 1-4）
# ==============================================================================
mkdir -p /home/hxzhang/scevanpy/validation/r_out

nohup /home/hxzhang/miniconda3/envs/r45/bin/Rscript /home/hxzhang/scevanpy/validation/scevanpy_benchmark.r \
  > /home/hxzhang/scevanpy/validation/r_benchmark.log 2>&1 &
PID_R=$!

# 同步在 sc 环境中执行全量单元测试（与 R 真值导出并行，缩短总耗时）
nohup /home/hxzhang/miniconda3/envs/sc/bin/python -m unittest discover -s /home/hxzhang/scevanpy/tests -v \
  > /home/hxzhang/scevanpy/validation/unittest.log 2>&1 &
PID_TEST=$!

wait "${PID_R}"
wait "${PID_TEST}"

# ==============================================================================
# 步骤 10：在 sc 环境中执行逐模块数值回归比对、端到端测速与可视化出图（步骤 5-8）
# ==============================================================================
nohup /home/hxzhang/miniconda3/envs/sc/bin/python /home/hxzhang/scevanpy/validation/scevanpy_benchmark.py \
  > /home/hxzhang/scevanpy/validation/py_benchmark.log 2>&1 &
PID_PY=$!

wait "${PID_PY}"

echo "=== 全部验证与测速步骤（步骤 1-10）已完成 ==="
cat /home/hxzhang/scevanpy/validation/deterministic_parity_report.csv
cat /home/hxzhang/scevanpy/validation/end_to_end_benchmark.csv
