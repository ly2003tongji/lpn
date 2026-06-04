#!/bin/bash
# 下载 LLaVA-1.5-7B 并启动 VLM 训练

echo "========================================="
echo "DriveNarrate VLM 训练设置"
echo "========================================="
echo ""

# 1. 停止当前训练
echo "🛑 停止当前 GRU 训练..."
pkill -f train_lite.py 2>/dev/null
sleep 2
echo "✅ 已停止"
echo ""

# 2. 创建 VLM 专用配置
echo "🔧 创建 VLM 训练配置..."

cat > configs/paper_vlm.json << 'EOF'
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
    "explanation_length": 64,
    "vocab_size": 32000,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2
  },
  "model": {
    "hidden_dim": 512,
    "num_heads": 8,
    "num_layers": 4,
    "dropout": 0.1,
    "top_k": 8,
    "relation_radius": 35.0,
    "gumbel_temperature": 1.0,
    "max_generation_length": 64
  },
  "training": {
    "seed": 42,
    "device": "cuda",
    "batch_size": 8,
    "num_epochs": 24,
    "learning_rate": 0.0001,
    "weight_decay": 0.01,
    "grad_clip_norm": 1.0,
    "lambda_exp": 1.0,
    "lambda_sparse": 0.01,
    "lambda_cf": 0.1,
    "num_workers": 4,
    "log_every": 50,
    "output_dir": "outputs/paper_vlm_experiment",
    "lr_scheduler": "cosine",
    "warmup_steps": 500,
    "gumbel_anneal": true,
    "gumbel_min_temp": 0.5,
    "use_amp": true,
    "model_variant": "ours"
  }
}
EOF

echo "✅ VLM 配置已创建: configs/paper_vlm.json"
echo ""

# 3. 显示配置说明
echo "📦 VLM 训练配置:"
echo "   模型: llava-hf/llava-1.5-7b-hf"
echo "   Batch size: 8 (VLM 需要更多显存)"
echo "   AMP: true (混合精度加速)"
echo "   Epochs: 24"
echo "   输出: outputs/paper_vlm_experiment/"
echo ""

# 4. 检查 GPU 内存
echo "💾 检查 GPU 状态..."
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader
echo ""

FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | xargs)
if [ "$FREE_MEM" -lt 14000 ]; then
    echo "⚠️  警告: GPU 可用内存 ${FREE_MEM}MB < 14GB"
    echo "   VLM 训练可能需要 >= 16GB GPU 内存"
    echo ""
    read -p "是否继续？(y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "❌ 取消训练"
        exit 0
    fi
fi

# 5. 启动 VLM 训练
echo "🚀 启动 VLM 训练..."
echo "   这将自动下载 LLaVA-1.5-7B (~14GB)"
echo "   首次下载可能需要 10-30 分钟"
echo ""

mkdir -p outputs/paper_vlm_experiment

nohup python3 scripts/train_lite.py \
  --config configs/paper_vlm.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf \
  > outputs/paper_vlm_experiment/training.log 2>&1 &

PID=$!

echo ""
echo "✅ VLM 训练已启动!"
echo "   PID: $PID"
echo "   日志: outputs/paper_vlm_experiment/training.log"
echo ""
echo "📊 监控训练:"
echo "   tail -f outputs/paper_vlm_experiment/training.log"
echo ""
echo "⏱️  预计时间: 12-16 小时"
echo ""
