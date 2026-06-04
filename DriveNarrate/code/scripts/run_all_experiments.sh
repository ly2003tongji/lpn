#!/usr/bin/env bash
# DriveNarrate++ 批量实验脚本
# 运行所有 6 个模型变体的训练 + 评估 + 干预分析，汇总结果
#
# 用法:
#   bash scripts/run_all_experiments.sh              # 运行所有变体
#   bash scripts/run_all_experiments.sh ours parallel # 仅运行指定变体
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# 所有变体列表
ALL_VARIANTS=(ours ours_no_ccl parallel shared_latent static_slot full_context)

# 如果命令行指定了变体，只运行这些
if [ $# -gt 0 ]; then
    VARIANTS=("$@")
else
    VARIANTS=("${ALL_VARIANTS[@]}")
fi

RESULTS_DIR="outputs/results_summary"
mkdir -p "$RESULTS_DIR"

echo "=============================================="
echo "  DriveNarrate++ 批量实验"
echo "=============================================="
echo "  变体列表: ${VARIANTS[*]}"
echo "  结果目录: $RESULTS_DIR"
echo "=============================================="
echo ""

# ========== 阶段 1: 训练所有变体 ==========
echo "========== [Phase 1] 训练 =========="
for variant in "${VARIANTS[@]}"; do
    config="configs/full_${variant}.json"
    if [ ! -f "$config" ]; then
        echo "  [SKIP] $config 不存在，跳过 $variant"
        continue
    fi

    output_dir=$(python3 -c "import json; print(json.load(open('$config'))['training']['output_dir'])")
    checkpoint="$output_dir/best.pt"

    if [ -f "$checkpoint" ]; then
        echo "  [SKIP] $variant 已有 checkpoint: $checkpoint"
    else
        echo "  [TRAIN] 开始训练 $variant ..."
        python3 scripts/train_lite.py --config "$config" 2>&1 | tee "$output_dir/train.log"
        echo "  [DONE] $variant 训练完成"
    fi
    echo ""
done

# ========== 阶段 2: 评估所有变体 ==========
echo "========== [Phase 2] 评估 =========="
EVAL_CSV="$RESULTS_DIR/metrics.csv"
echo "variant,ADE,FDE,CR,CR_lon,CR_lat,CR_comp,SSA,SSA_lon,SSA_lat,SSA_reason,ROR,PA" > "$EVAL_CSV"

for variant in "${VARIANTS[@]}"; do
    config="configs/full_${variant}.json"
    if [ ! -f "$config" ]; then
        continue
    fi

    output_dir=$(python3 -c "import json; print(json.load(open('$config'))['training']['output_dir'])")
    checkpoint="$output_dir/best.pt"

    if [ ! -f "$checkpoint" ]; then
        echo "  [SKIP] $variant 无 checkpoint，跳过评估"
        continue
    fi

    echo "  [EVAL] 评估 $variant ..."
    python3 -c "
import sys, json
sys.path.insert(0, 'src')
from drivenarrate.config import load_experiment_config
from drivenarrate.training import resolve_device
# 复用 evaluate.py 的逻辑
sys.path.insert(0, 'scripts')
from evaluate import evaluate_checkpoint

config = load_experiment_config('$config')
device = resolve_device(config.training.device)
metrics, summary = evaluate_checkpoint('$checkpoint', config, device)

# 输出到 CSV
vals = [metrics.get(k, 0.0) for k in ['ADE','FDE','CR','CR_lon','CR_lat','CR_comp','SSA','SSA_lon','SSA_lat','SSA_reason','ROR','PA']]
line = '$variant,' + ','.join(f'{v:.4f}' for v in vals)
print(line)
print()
print(summary)
" 2>&1 | tee "$output_dir/eval.log"

    # 提取 CSV 行（第一个含逗号的行）
    csv_line=$(grep "^${variant}," "$output_dir/eval.log" | head -1)
    if [ -n "$csv_line" ]; then
        echo "$csv_line" >> "$EVAL_CSV"
    fi
    echo ""
done

echo "  评估结果保存到: $EVAL_CSV"

# ========== 阶段 3: 干预分析（仅 ours 和 ours_no_ccl） ==========
echo ""
echo "========== [Phase 3] 干预分析 =========="
for variant in ours ours_no_ccl; do
    # 检查是否在运行列表中
    if [[ ! " ${VARIANTS[*]} " =~ " ${variant} " ]]; then
        continue
    fi

    config="configs/full_${variant}.json"
    if [ ! -f "$config" ]; then
        continue
    fi

    output_dir=$(python3 -c "import json; print(json.load(open('$config'))['training']['output_dir'])")
    checkpoint="$output_dir/best.pt"

    if [ ! -f "$checkpoint" ]; then
        echo "  [SKIP] $variant 无 checkpoint"
        continue
    fi

    echo "  [INTERVENTION] $variant ..."
    python3 scripts/run_intervention.py \
        --config "$config" \
        --checkpoint "$checkpoint" \
        --max-samples 200 2>&1 | tee "$output_dir/intervention.log"
    echo ""
done

# ========== 阶段 4: 汇总结果 ==========
echo ""
echo "=============================================="
echo "  实验结果汇总"
echo "=============================================="
if [ -f "$EVAL_CSV" ]; then
    echo ""
    echo "--- 指标对比 (CSV) ---"
    column -t -s, "$EVAL_CSV" 2>/dev/null || cat "$EVAL_CSV"
fi

echo ""
echo "完成! 结果保存在: $RESULTS_DIR/"
echo "  - metrics.csv: 所有变体的评估指标"
echo "  - 各 outputs/full_*/: 训练日志、checkpoint、评估日志"
