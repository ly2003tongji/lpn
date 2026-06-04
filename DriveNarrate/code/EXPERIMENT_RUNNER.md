# DriveNarrate 实验运行指南

## 📊 论文实验设置

本实验完全按照论文 **DriveNarrate: Shared Intervenable Decision Bottlenecks for Faithful Vision-Language-Action Driving** 的设置运行。

### 实验配置

#### 1. 数据集
- **数据集**: nuScenes
- **训练集**: 23,930 个样本
- **验证集**: 根据 val.pt 确定
- **特征维度**:
  - Ego features: 5
  - Agent features: 18 (最多 20 个 agent)
  - Map features: 9 (最多 30 个 map elements)

#### 2. 模型架构 (论文 Section 3)
- **Hidden dimension**: 512
- **Relation encoder**: 4 层, 8 heads
- **Bottleneck top-K**: 8
- **Relation radius**: 35.0
- **Gumbel temperature**: 1.0 → 0.1 (annealed)

#### 3. 训练超参数 (论文 Section 4)
- **Optimizer**: AdamW
- **Learning rate**: 2e-4 (cosine schedule)
- **Warmup steps**: 500
- **Weight decay**: 0.05
- **Batch size**: 32
- **Epochs**: 24
- **Loss coefficients**:
  - λ_exp = 1.0
  - λ_sparse = 0.1
  - λ_cf = 0.3

---

## 🚀 运行实验

### 方法 1: 运行单个实验

#### 主实验 (Ours - DriveNarrate)
```bash
python3 scripts/train_lite.py --config configs/paper_main.json
```

**预期结果** (论文 Table 2):
- ADE: 0.356
- FDE: 0.771
- CR: 6.2%
- SSA: 79.5
- ROR: 75.1
- PA: 77.3

#### Ablation: Ours w/o CCL
```bash
python3 scripts/train_lite.py --config configs/ablation_no_ccl.json
```

**预期结果**:
- ADE: 0.362
- CR: 9.6%

#### Ablation: Full-Context w/o Selection
```bash
python3 scripts/train_lite.py --config configs/ablation_full_context.json
```

**预期结果**:
- ADE: 0.366
- CR: 13.1%

#### Baseline: Parallel Decoder
```bash
python3 scripts/train_lite.py --config configs/paper_main.json --variant parallel
```

**预期结果**:
- ADE: 0.391
- CR: 17.2%

---

### 方法 2: 运行所有实验 (自动化)

```bash
chmod +x run_all_experiments.sh
./run_all_experiments.sh
```

这将依次运行：
1. ✅ Ours (DriveNarrate)
2. ✅ Ours w/o CCL
3. ✅ Full-Context w/o Selection
4. ✅ Parallel Decoder

---

### 方法 3: 使用 VLM 解释头 (论文标准)

如果需要使用冻结的 7B VLM 作为解释头（完全符合论文）：

```bash
python3 scripts/train_lite.py \
  --config configs/paper_main.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf
```

**注意**:
- 需要 >= 16GB GPU 内存
- 当前默认使用轻量级 GRU 解释头进行测试
- VLM 头会显著增加训练时间

---

## 📈 监控训练进度

### 查看实时输出
训练脚本会每 50 步打印一次日志：
```
[Epoch 01] lr=2.00e-04 temp=1.000 train=2.3456 val=2.4567 (traj=0.5678 exp=1.2345 sp=0.1234 cf=0.5301)
```

### 查看检查点
训练过程中会自动保存最佳模型：
```
outputs/paper_main_experiment/best.pt
```

### 查看 GPU 使用
```bash
nvidia-smi
# 或
nvitop
```

---

## 📋 实验检查清单

### 论文 Table 2: Main Results (Matched Supervision)

| Method | ADE↓ | FDE↓ | CR↓ | SSA↑ | ROR↑ | PA↑ |
|--------|------|------|-----|------|------|-----|
| Parallel-Dec. | 0.391 | 0.849 | 17.2 | 61.8 | 56.3 | 59.4 |
| Static-Slot | 0.368 | 0.798 | 11.5 | 70.1 | 65.4 | 68.7 |
| **Ours w/o CCL** | 0.362 | 0.786 | 9.6 | 74.3 | 69.8 | 71.5 |
| Full-Context w/o Selection | 0.366 | 0.795 | 13.1 | 68.5 | 63.9 | 66.4 |
| **Ours (DriveNarrate)** | **0.356** | **0.771** | **6.2** | **79.5** | **75.1** | **77.3** |

### 论文 Table 4: Ablation Study

| Variant | Rel. Enc. | Selection | CCL | Shared Bottleneck | ADE↓ | CR↓ | SSA↑ | ROR↑ |
|---------|-----------|-----------|-----|-------------------|------|-----|------|------|
| **Ours** | ✓ | ✓ | ✓ | ✓ | **0.356** | **6.2** | **79.5** | **75.1** |
| Full-Context w/o Selection | ✓ | ✗ | ✓ | ✓ | 0.366 | 13.1 | 68.5 | 63.9 |
| Ours w/o CCL | ✓ | ✓ | ✗ | ✓ | 0.362 | 9.6 | 74.3 | 69.8 |
| Shared-Latent | ✗ | ✗ | ✗ | ✓ | 0.394 | 15.1 | 65.2 | 60.4 |
| Parallel-Dec. | ✗ | ✗ | ✗ | ✗ | 0.391 | 17.2 | 61.8 | 56.3 |

---

## ⚙️ 配置文件说明

### 核心配置项

| 配置项 | 值 | 说明 |
|--------|-----|------|
| `dataset.kind` | "nuscenes" | 数据集类型 |
| `model.hidden_dim` | 512 | 隐藏层维度 |
| `model.num_layers` | 4 | Relation encoder 层数 |
| `model.top_k` | 8 | Bottleneck 选择的节点数 |
| `training.batch_size` | 32 | 批次大小 |
| `training.num_epochs` | 24 | 训练轮数 |
| `training.learning_rate` | 0.0002 | 学习率 |
| `training.lambda_cf` | 0.3 | CCL 损失权重 |
| `training.gumbel_anneal` | true | 启用温度退火 |

---

## 🔍 故障排除

### 问题 1: GPU 内存不足
```
RuntimeError: CUDA out of memory
```
**解决方案**:
- 减少 batch_size: 32 → 16
- 使用 gradient accumulation
- 使用轻量级 GRU 头而非 VLM 头

### 问题 2: 数据集加载错误
```
FileNotFoundError: 缓存文件不存在
```
**解决方案**:
- 确认 `data_cache/nuscenes_full/` 存在
- 运行数据提取脚本

### 问题 3: 训练卡住
**检查**:
- GPU 使用率: `nvidia-smi`
- 数据加载是否正常
- 减少 num_workers

---

## 📊 结果收集

训练完成后，结果保存在:
```
outputs/
├── paper_main_experiment/
│   └── best.pt
├── ablation_no_ccl/
│   └── best.pt
├── ablation_full_context/
│   └── best.pt
└── baseline_parallel/
    └── best.pt
```

使用以下命令评估模型:
```bash
python3 scripts/evaluate.py --checkpoint outputs/paper_main_experiment/best.pt
```

---

## 📝 注意事项

1. **训练时间**: 完整 24 epochs 在单张 H20 GPU 上约需 6-8 小时
2. **存储空间**: 所有实验的检查点约需 10-15 GB
3. **VLM 头**: 使用 `--use-vlm` 需要额外 14GB GPU 内存
4. **可复现性**: 已设置随机种子 (seed=42)

---

## 🎯 下一步

训练完成后:
1. 运行评估脚本计算 CR, SSA, ROR, PA 指标
2. 生成对比表格 (Table 2, Table 4)
3. 可视化训练曲线
4. 运行干预实验 (Section 5.4)
5. 生成定性结果 (Figure 4)

---

**最后更新**: 2026-04-08  
**状态**: 🟡 实验运行中
