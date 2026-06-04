#!/bin/bash
# DriveNarrate++ 完整训练脚本（论文对齐版本）
# 根据 EXPERIMENT_GUIDE.md 中的实验优先级设计

set -e

CONFIG_DIR="configs"
OUTPUT_DIR="outputs"

echo "========================================="
echo " DriveNarrate++ Training Pipeline"
echo "========================================="
echo ""

# ========== Phase 0: Smoke Test ==========
echo "Phase 0: Smoke Test (Dummy Data)"
echo "-----------------------------------"
python3 scripts/train_lite.py \
  --config ${CONFIG_DIR}/lite_base.json \
  --variant ours

echo ""
echo "✓ Smoke test completed"
echo ""

# ========== Phase 1: Architecture Screening ==========
echo "Phase 1: Architecture Screening (Small Scale)"
echo "------------------------------------------------"

# 创建小规模配置
cat > ${CONFIG_DIR}/screening_1k.json << 'EOF'
{
  "dataset": {
    "kind": "nuscenes",
    "train_path": "data_cache/nuscenes_screening/train_1k.pt",
    "val_path": "data_cache/nuscenes_screening/val_200.pt",
    "ego_feature_dim": 512,
    "agent_feature_dim": 512,
    "map_feature_dim": 512,
    "max_agents": 15,
    "max_maps": 30,
    "trajectory_horizon": 6,
    "explanation_length": 32,
    "vocab_size": 50257
  },
  "model": {
    "hidden_dim": 512,
    "num_heads": 8,
    "num_layers": 4,
    "dropout": 0.1,
    "top_k": 8,
    "relation_radius": 35.0,
    "gumbel_temperature": 1.0,
    "max_generation_length": 32
  },
  "training": {
    "seed": 42,
    "device": "cuda",
    "batch_size": 16,
    "num_epochs": 10,
    "learning_rate": 0.0002,
    "weight_decay": 0.05,
    "grad_clip_norm": 1.0,
    "lambda_exp": 1.0,
    "lambda_sparse": 0.1,
    "lambda_cf": 0.3,
    "num_workers": 4,
    "log_every": 10,
    "output_dir": "outputs/screening_1k",
    "lr_scheduler": "cosine",
    "warmup_steps": 500,
    "gumbel_anneal": true,
    "gumbel_min_temp": 0.1,
    "use_amp": true
  }
}
EOF

# 训练三个关键变体
for VARIANT in ours ours_w/o_ccl parallel; do
  echo "Training variant: ${VARIANT}"
  python3 scripts/train_lite.py \
    --config ${CONFIG_DIR}/screening_1k.json \
    --variant ${VARIANT} \
    --use-vlm \
    --llm-model llava-hf/llava-1.5-7b-hf
done

echo ""
echo "✓ Architecture screening completed"
echo ""

# ========== Phase 2: Main Experiment ==========
echo "Phase 2: Main Matched-Supervision Experiment"
echo "----------------------------------------------"

VARIANTS=("parallel" "shared_latent" "static_slot" "full_context" "ours_w/o_ccl" "ours")

for VARIANT in "${VARIANTS[@]}"; do
  echo ""
  echo "Training: ${VARIANT}"
  python3 scripts/train_lite.py \
    --config ${CONFIG_DIR}/nuscenes_main.json \
    --variant ${VARIANT} \
    --use-vlm \
    --llm-model llava-hf/llava-1.5-7b-hf
done

echo ""
echo "✓ Main experiment completed"
echo ""

# ========== Phase 3: Intervention Analysis ==========
echo "Phase 3: Intervention-Based Faithfulness Analysis"
echo "---------------------------------------------------"

python3 scripts/run_intervention.py \
  --config ${CONFIG_DIR}/nuscenes_main.json \
  --checkpoint ${OUTPUT_DIR}/nuscenes_main/best.pt \
  --max-samples 200

python3 scripts/run_intervention.py \
  --config ${CONFIG_DIR}/nuscenes_main.json \
  --checkpoint ${OUTPUT_DIR}/nuscenes_main_ours_w/o_ccl/best.pt \
  --max-samples 200

echo ""
echo "✓ Intervention analysis completed"
echo ""

# ========== Phase 4: Evaluation ==========
echo "Phase 4: Full Evaluation"
echo "-------------------------"

python3 scripts/evaluate.py \
  --config ${CONFIG_DIR}/nuscenes_main.json \
  --checkpoint ${OUTPUT_DIR}/nuscenes_main/best.pt

echo ""
echo "========================================="
echo " All Phases Completed!"
echo "========================================="
echo ""
echo "Results saved to:"
echo "  - Main experiment: ${OUTPUT_DIR}/nuscenes_main/"
echo "  - Intervention: ${OUTPUT_DIR}/nuscenes_main/intervention_results.json"
echo ""
echo "Next steps:"
echo "  1. Check results/summary.csv for metrics"
echo "  2. Generate figures: python3 scripts/generate_figures.py"
echo "  3. Run dropout analysis: python3 scripts/run_dropout_analysis.py"
