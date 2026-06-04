#!/bin/bash
# DriveNarrate 论文实验运行脚本
# 按照论文 Table 2 和 Table 4 的设置运行所有实验

set -e

echo "========================================="
echo "DriveNarrate Paper Experiments"
echo "========================================="
echo ""

# 实验 1: 主实验 - Ours (DriveNarrate)
echo "[1/4] Running Main Experiment: Ours (DriveNarrate)"
echo "Config: configs/paper_main.json"
echo "Expected: ADE=0.356, CR=6.2%"
python3 scripts/train_lite.py --config configs/paper_main.json
echo ""

# 实验 2: Ablation - Ours w/o CCL
echo "[2/4] Running Ablation: Ours w/o CCL"
echo "Config: configs/ablation_no_ccl.json"
echo "Expected: ADE=0.362, CR=9.6%"
python3 scripts/train_lite.py --config configs/ablation_no_ccl.json
echo ""

# 实验 3: Ablation - Full-Context w/o Selection
echo "[3/4] Running Ablation: Full-Context w/o Selection"
echo "Config: configs/ablation_full_context.json"
echo "Expected: ADE=0.366, CR=13.1%"
python3 scripts/train_lite.py --config configs/ablation_full_context.json
echo ""

# 实验 4: Baseline - Parallel Decoder
echo "[4/4] Running Baseline: Parallel Decoder"
echo "Expected: ADE=0.391, CR=17.2%"
python3 scripts/train_lite.py --config configs/paper_main.json --variant parallel
echo ""

echo "========================================="
echo "All experiments completed!"
echo "========================================="
echo ""
echo "Results saved in:"
echo "  - outputs/paper_main_experiment/"
echo "  - outputs/ablation_no_ccl/"
echo "  - outputs/ablation_full_context/"
echo "  - outputs/baseline_parallel/"
echo ""
echo "Next step: Run evaluation metrics (CR, SSA, ROR, PA)"
