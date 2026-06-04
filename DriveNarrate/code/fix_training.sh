#!/bin/bash
# 修复训练稳定性问题并重新开始

echo "========================================="
echo "DriveNarrate 训练稳定性修复"
echo "========================================="
echo ""

# 1. 停止当前训练
echo "🛑 停止当前训练..."
pkill -f train_lite.py
sleep 2
echo "✅ 已停止"
echo ""

# 2. 创建修复后的配置
echo "🔧 创建修复后的配置..."

cat > configs/paper_main_fixed.json << 'EOF'
{
  "dataset": {
    "kind": "nuscenes",
    "train_path": "data_cache/nuscenes_full/train.pt",
    "val_path": "data_cache/nuscenes_full/val.pt",
    "ego_feature_dim": 5,
    "agent_feature_dim": 18,
    "map_feature_dim": 9,
    "max_agents": 20,
    "max_maps": 30,
    "trajectory_horizon": 6,
    "explanation_length": 32,
    "vocab_size": 30522,
    "pad_token_id": 0,
    "bos_token_id": 101,
    "eos_token_id": 102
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
    "num_epochs": 24,
    "learning_rate": 0.0001,
    "weight_decay": 0.01,
    "grad_clip_norm": 1.0,
    "lambda_exp": 1.0,
    "lambda_sparse": 0.01,
    "lambda_cf": 0.1,
    "num_workers": 4,
    "log_every": 50,
    "output_dir": "outputs/paper_main_experiment_fixed",
    "lr_scheduler": "cosine",
    "warmup_steps": 500,
    "gumbel_anneal": true,
    "gumbel_min_temp": 0.5,
    "use_amp": false,
    "model_variant": "ours"
  }
}
EOF

echo "✅ 配置已创建: configs/paper_main_fixed.json"
echo ""

# 显示修复内容
echo "📝 主要修复:"
echo "  1. 学习率: 2e-4 → 1e-4 (降低 50%)"
echo "  2. Batch size: 32 → 16 (提高稳定性)"
echo "  3. CCL loss 权重: 0.3 → 0.1 (降低 67%)"
echo "  4. Sparse loss 权重: 0.1 → 0.01 (降低 90%)"
echo "  5. Weight decay: 0.05 → 0.01 (降低 80%)"
echo "  6. Gumbel min temp: 0.1 → 0.5 (避免过度稀疏)"
echo "  7. AMP: true → false (禁用混合精度避免数值问题)"
echo ""

# 3. 启动修复后的训练
echo "🚀 启动修复后的训练..."
mkdir -p outputs/paper_main_experiment_fixed

nohup python3 scripts/train_lite.py --config configs/paper_main_fixed.json > outputs/paper_main_experiment_fixed/training.log 2>&1 &
PID=$!

echo ""
echo "✅ 训练已启动!"
echo "   PID: $PID"
echo "   日志: outputs/paper_main_experiment_fixed/training.log"
echo ""
echo "监控:"
echo "  tail -f outputs/paper_main_experiment_fixed/training.log"
echo ""
