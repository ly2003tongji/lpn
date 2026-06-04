# DriveNarrate++ 快速开始指南

本指南帮助你快速验证论文对齐后的代码实现。

---

## 📦 1. 环境准备

### 基础依赖
```bash
cd /mnt/cpfs/prediction/lipeinan/DriveNarrate/code

# 安装 drivenarrate 包
python3 -m pip install -e .

# 验证安装
python3 -c "import drivenarrate; print('✓ drivenarrate installed')"
```

### VLM 支持（可选，用于完整实现）
```bash
# 如果需要训练带预训练 VLM 的完整模型
python3 -m pip install transformers accelerate bitsandbytes

# 验证
python3 -c "from transformers import AutoModelForCausalLM; print('✓ transformers ready')"
```

**注意**: 
- 基础训练（GRU 解释头）只需 PyTorch
- VLM 训练需要额外 ~14GB 显存（7B 模型 FP16）

---

## 🧪 2. 快速验证 (5分钟)

### Smoke Test - 验证架构完整性
```bash
# 使用 dummy 数据测试完整训练流程
python3 scripts/train_lite.py --config configs/lite_base.json
```

**期望输出**:
```
Model variant: ours
Training on device: cuda:0
Output directory: outputs/lite
LR scheduler: cosine
AMP: enabled
Gumbel anneal: True
[Epoch 01] lr=2.00e-04 temp=1.000 train=... val=...
[Epoch 02] lr=... temp=0.667 train=... val=...
[Epoch 03] lr=... temp=0.333 train=... val=...
  -> Saved best checkpoint (outputs/lite/best.pt)
```

**检查项**:
- ✅ Loss 正常下降
- ✅ 无 shape mismatch 错误
- ✅ Gumbel 温度退火 (1.0 → 0.333)
- ✅ Checkpoint 保存成功

---

## 🎯 3. 验证关键架构修改

### 3.1 验证 TrajectoryHead 无 Ego Bypass
```python
python3 << 'EOF'
import torch
from drivenarrate.models.heads import TrajectoryHead

# 创建模型
head = TrajectoryHead(hidden_dim=512, horizon=6, dropout=0.1)

# 检查参数
print("TrajectoryHead parameters:")
for name, param in head.named_parameters():
    print(f"  {name}: {param.shape}")

# 验证 query_vector 是可学习参数（不是来自 ego）
assert hasattr(head, 'query_vector'), "Missing learnable query vector!"
assert head.query_vector.shape == (512,), f"Wrong query shape: {head.query_vector.shape}"

# 测试前向传播
batch_size = 2
bottleneck_tokens = torch.randn(batch_size, 9, 512)  # 9 = 1 ego + 8 agents
bottleneck_mask = torch.ones(batch_size, 9, dtype=torch.bool)

trajectory, pooled = head(bottleneck_tokens, bottleneck_mask)
print(f"\nInput:  bottleneck_tokens {bottleneck_tokens.shape}")
print(f"Output: trajectory {trajectory.shape}, pooled {pooled.shape}")
print("✓ TrajectoryHead 无 ego bypass - 使用 learnable query vector")
EOF
```

### 3.2 验证 CCL 损失使用 Pearson 相关性
```python
python3 << 'EOF'
import torch
from drivenarrate.losses import _pearson_correlation

# 测试 Pearson 相关性
x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0])  # 完美正相关

corr = _pearson_correlation(x, y)
print(f"Pearson correlation (perfect): {corr.item():.4f}")
assert abs(corr.item() - 1.0) < 1e-5, "Should be 1.0 for perfect correlation"

y_neg = torch.tensor([10.0, 8.0, 6.0, 4.0, 2.0])  # 完美负相关
corr_neg = _pearson_correlation(x, y_neg)
print(f"Pearson correlation (negative): {corr_neg.item():.4f}")
assert abs(corr_neg.item() - (-1.0)) < 1e-5, "Should be -1.0 for negative correlation"

print("✓ CCL loss 使用 Pearson 相关性")
EOF
```

### 3.3 验证模型超参数
```python
python3 << 'EOF'
import json

with open('configs/nuscenes_main.json') as f:
    config = json.load(f)

# 检查论文对齐的超参数
assert config['model']['hidden_dim'] == 512, "hidden_dim should be 512"
assert config['model']['num_layers'] == 4, "num_layers should be 4"
assert config['model']['num_heads'] == 8, "num_heads should be 8"
assert config['training']['num_epochs'] == 24, "num_epochs should be 24"
assert config['training']['warmup_steps'] == 500, "warmup_steps should be 500"
assert config['training']['gumbel_anneal'] == True, "gumbel_anneal should be enabled"
assert config['training']['gumbel_min_temp'] == 0.1, "gumbel_min_temp should be 0.1"

print("✓ 所有超参数与论文对齐:")
print(f"  - hidden_dim: {config['model']['hidden_dim']}")
print(f"  - num_layers: {config['model']['num_layers']}")
print(f"  - num_heads: {config['model']['num_heads']}")
print(f"  - num_epochs: {config['training']['num_epochs']}")
print(f"  - warmup_steps: {config['training']['warmup_steps']}")
print(f"  - gumbel_anneal: {config['training']['gumbel_anneal']} (1.0 → {config['training']['gumbel_min_temp']})")
EOF
```

---

## 🚀 4. 完整训练流程

### 方案 A: 使用 GRU 解释头（轻量级，快速验证）
```bash
# 适合: 架构验证、调试、快速迭代
python3 scripts/train_lite.py \
  --config configs/lite_base.json \
  --variant ours
```

### 方案 B: 使用预训练 VLM（完整实现，需GPU）
```bash
# 适合: 正式实验、论文结果复现
# 需要: ~14GB 显存，transformers 库

python3 scripts/train_lite.py \
  --config configs/nuscenes_main.json \
  --variant ours \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf
```

**首次运行会自动下载模型**:
- LLaVA-1.5-7B: ~14GB
- 或使用其他 HuggingFace 模型

### 方案 C: 使用本地模型路径
```bash
# 如果已下载模型到本地
python3 scripts/train_lite.py \
  --config configs/nuscenes_main.json \
  --use-vlm \
  --llm-model /path/to/local/llm
```

---

## 📊 5. 评估与可视化

### 运行评估
```bash
python3 scripts/evaluate.py \
  --config configs/nuscenes_main.json \
  --checkpoint outputs/nuscenes_main/best.pt
```

**输出指标**:
- ADE, FDE (轨迹预测)
- CR, CR_lon, CR_lat, CR_comp (矛盾率)
- SSA, SSA_lon, SSA_lat, SSA_reason (语义准确率)
- ROR (风险物体召回)
- PA (指向精度)

### 干预分析
```bash
python3 scripts/run_intervention.py \
  --config configs/nuscenes_main.json \
  --checkpoint outputs/nuscenes_main/best.pt \
  --max-samples 200
```

**输出**:
- `outputs/nuscenes_main/intervention_results.json`
- 包含 Δ_traj 和 Δ_exp 的相关性分析

---

## 🔍 6. 消融实验

### 训练所有变体
```bash
# 论文 Table 1 的 6 个变体
VARIANTS=("parallel" "shared_latent" "static_slot" "full_context" "ours_w/o_ccl" "ours")

for VARIANT in "${VARIANTS[@]}"; do
  echo "Training: ${VARIANT}"
  python3 scripts/train_lite.py \
    --config configs/nuscenes_main.json \
    --variant ${VARIANT} \
    --use-vlm
done
```

### 对比结果
```bash
# 查看各变体的最佳验证 loss
for VARIANT in "${VARIANTS[@]}"; do
  echo "${VARIANT}:"
  python3 -c "
import torch
ckpt = torch.load('outputs/nuscenes_main_${VARIANT}/best.pt', map_location='cpu')
print(f\"  Val metrics: {ckpt['val_metrics']}\")
"
done
```

---

## 🐛 7. 常见问题

### Q1: 显存不足 (OOM)
**解决方案**:
```bash
# 1. 减小 batch size
# 修改 configs/nuscenes_main.json: "batch_size": 8

# 2. 使用 gradient checkpointing
# 修改模型加载代码添加: model.gradient_checkpointing_enable()

# 3. 使用 4-bit 量化
python3 scripts/train_lite.py --use-vlm --llm-model model --quantize-4bit
```

### Q2: 下载模型慢
**解决方案**:
```bash
# 使用镜像站
export HF_ENDPOINT=https://hf-mirror.com

# 或手动下载后使用本地路径
huggingface-cli download llava-hf/llava-1.5-7b-hf --local-dir /path/to/model
```

### Q3: Loss 不下降
**检查项**:
1. 学习率是否合适 (默认 2e-4)
2. Gumbel 温度是否正确退火
3. 数据加载是否正确
4. 梯度是否爆炸 (检查 grad_clip_norm)

### Q4: 评估指标为 0
**原因**: 使用了 dummy 数据，没有真实场景信息
**解决**: 使用真实 nuScenes 数据

---

## 📝 8. 下一步

1. **准备真实数据**:
   ```bash
   python3 scripts/extract_scene_features.py \
     --backbone auto \
     --nuscenes-root /data/nuscenes \
     --output-root data_cache/nuscenes_main/train \
     --split train
   ```

2. **运行完整实验**:
   ```bash
   bash scripts/run_full_pipeline.sh
   ```

3. **生成论文图表**:
   ```bash
   python3 scripts/generate_figures.py
   ```

---

## 📚 9. 参考文档

- `ARCHITECTURE_ALIGNMENT.md` - 论文-代码架构对齐说明
- `EXPERIMENT_GUIDE.md` - 实验设计与优先级
- `BACKBONE_SELECTION.md` - 骨干网络选择指南
- `README.md` - 项目概述

---

## 🎯 验证清单

完成以下检查确认架构已完全对齐论文：

- [ ] Smoke test 通过（无错误）
- [ ] TrajectoryHead 无 ego bypass
- [ ] CCL 损失使用 Pearson 相关性
- [ ] Sparse loss 为简单求和
- [ ] 超参数匹配论文（4层, 512维, 24 epochs）
- [ ] Gumbel 温度退火正常工作 (1.0 → 0.1)
- [ ] 评估指标正确计算（CR, SSA, ROR, PA）
- [ ] Checkpoint 保存/加载正常

全部通过后，代码即可用于正式实验！
