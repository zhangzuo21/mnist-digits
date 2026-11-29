#!/usr/bin/env bash
# 一键复现全部实验、图表与表格。
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts/prepare_data.py --zip data/mnist.zip
python tests/test_smoke.py

python scripts/run_experiments.py --group all --device cpu
python scripts/run_final.py --device cpu
python scripts/run_robustness.py --device cpu \
    --models final_mlp final_cnn_noaug final_cnn \
    --labels "MLP（BN+增强）" "CNN（无增强）" "CNN（增强）"

python scripts/make_figures.py
python scripts/make_tables.py
