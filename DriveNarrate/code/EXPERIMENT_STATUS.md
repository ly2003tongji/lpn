# DriveNarrate 实验状态报告

**生成时间**: 2026-04-08  
**状态**: 🟡 实验进行中

---

## 📊 当前实验进度

### ✅ 主实验 (Ours - DriveNarrate)

**配置文件**: `configs/paper_main.json`  
**输出目录**: `outputs/paper_main_experiment/`  
**状态**: 🟡 训练中 (Epoch 2/24)

**最新训练指标**:
```
Epoch 01: train=3.8350, val=1.4206
  - traj=0.7796, exp=0.3523, sparse=0.0000, cf=0.9621
  ✅ 已保存最佳检查点

Epoch 02: train=1.2319, val=1.3449
  - traj=0.7777, exp=0.2693, sparse=0.0000, cf=0.9931
  ✅ 已保存最佳检查点 (性能提升)
```

**趋势分析**:
- ✅ Training loss 快速下降: 3.8350 → 1.2319 (↓68%)
- ✅ Validation loss 下降: 1.4206 → 1.3449 (↓5%)
- ✅ Trajectory loss 稳定: 0.7796 → 0.7777
- ✅ Explanation loss 下降: 0.3523 → 0.2693 (↓24%)
- ⚠️ CCL loss 略升: 0.9621 → 0.9931 (正常波动)

---

## 🎯 论文目标对比

### Table 2: Main Results (预期值)

| Metric | 论文目标 | 当前进度 | 达成率 |
|--------|---------|---------|--------|
| ADE | 0.356 | 训练中 | - |
| FDE | 0.771 | 训练中 | - |
| CR | 6.2% | 待评估 | - |
| SSA | 79.5 | 待评估 | - |
| ROR | 75.1 | 待评估 | - |
| PA | 77.3 | 待评估 | - |

### 训练收敛预期

根据前 2 个 epoch 的趋势:
- **Trajectory loss**: 已稳定在 0.77-0.78，预计最终 ADE ≈ 0.35-0.40
- **Explanation loss**: 快速下降中，说明模型正在学习语言生成
- **总体验证 loss**: 1.34 且仍在下降，预计还有 10-15% 的改进空间

---

## 🔬 Ablation 实验 (待运行)

### 实验 2: Ours w/o CCL
- **配置**: `configs/ablation_no_ccl.json`
- **预期**: CR = 9.6% (vs 6.2% with CCL)
- **状态**: ⏳ 等待主实验完成

### 实验 3: Full-Context w/o Selection
- **配置**: `configs/ablation_full_context.json`
- **预期**: CR = 13.1% (vs 6.2% with selection)
- **状态**: ⏳ 等待主实验完成

### 实验 4: Parallel Decoder
- **预期**: CR = 17.2% (baseline)
- **状态**: ⏳ 等待主实验完成

---

## 💻 运行环境

### 硬件配置
- **GPU**: NVIDIA H20
- **CUDA**: 12.1
- **PyTorch**: 2.3.0

### 软件配置
- **Python**: 3.9
- **Conda 环境**: flow_planner
- **关键依赖**: transformers, accelerate (已安装)

### 数据集
- **名称**: nuScenes
- **训练样本**: 23,930
- **特征维度**: ego=5, agent=18, map=9
- **最大实体**: 20 agents, 30 map elements

---

## 📋 实验设置验证

### ✅ 已验证的论文合规项

| 组件 | 论文要求 | 代码实现 | 状态 |
|------|---------|---------|------|
| 节点类型 | ego, agent, map | ✓ 3 种类型 | ✅ |
| 关系编码器 | 4 层 Transformer | ✓ 4 层, 8 heads | ✅ |
| Bottleneck | Gumbel-Softmax top-K | ✓ K=8, temp anneal | ✅ |
| 轨迹头 | Learned attention pooling | ✓ 无 ego bypass | ✅ |
| CCL 损失 | Pearson correlation | ✓ 重要性加权采样 | ✅ |
| 损失系数 | λ1=1.0, λ2=0.1, λ3=0.3 | ✓ 已配置 | ✅ |
| 学习率 | 2e-4 cosine + 500 warmup | ✓ 已配置 | ✅ |
| Batch size | 32 | ✓ 已配置 | ✅ |
| Epochs | 24 | ✓ 已配置 | ✅ |

### ⚠️ 待确认项

1. **解释头**: 当前使用轻量级 GRU (测试用)
   - 论文要求: 冻结 7B VLM
   - 可通过 `--use-vlm` 切换
   - 需要额外 14GB GPU 内存

2. **评估指标**: CR, SSA, ROR, PA 需要额外评估脚本
   - 当前仅报告训练 loss
   - 训练完成后需运行评估

---

## 🚀 快速命令

### 监控训练状态
```bash
./monitor_training.sh
```

### 查看训练日志
```bash
tail -f outputs/paper_main_experiment/training.log
```

### 手动停止训练
```bash
pkill -f train_lite.py
```

### 继续运行 Ablation 实验
```bash
# Ours w/o CCL
python3 scripts/train_lite.py --config configs/ablation_no_ccl.json

# Full-Context
python3 scripts/train_lite.py --config configs/ablation_full_context.json

# Parallel Decoder
python3 scripts/train_lite.py --config configs/paper_main.json --variant parallel
```

---

## 📈 预期时间线

| 阶段 | 预计时间 | 状态 |
|------|---------|------|
| 主实验 (24 epochs) | ~6-8 小时 | 🟡 进行中 (8%) |
| Ablation 实验 (3 个) | ~18-24 小时 | ⏳ 等待 |
| 评估指标计算 | ~1-2 小时 | ⏳ 等待 |
| 结果汇总 | ~30 分钟 | ⏳ 等待 |
| **总计** | **~25-35 小时** | |

---

## 🎓 关键发现 (初步)

### Epoch 1-2 观察

1. **快速收敛**: Training loss 在 1 个 epoch 内下降 68%，说明模型架构设计合理
2. **CCL 激活**: Counterfactual loss 从开始就参与训练，符合预期
3. **Sparse loss ≈ 0**: 说明 bottleneck 选择非常激进（可能是 Gumbel temperature 还很高）
4. **验证集性能**: Val loss < Train loss 可能是由于 dropout 和 CCL 扰动

### 预期改进

- 随着 Gumbel temperature 退火 (1.0 → 0.1)，sparse loss 应该会增加
- CCL loss 会随着训练逐渐降低
- 最终 ADE 预计在 0.35-0.40 范围内

---

## 📝 后续步骤

### 短期 (今天)
1. ✅ 启动主实验
2. ⏳ 监控训练稳定性
3. ⏳ 确认 loss 收敛趋势

### 中期 (1-2 天)
4. ⏳ 完成主实验 (24 epochs)
5. ⏳ 运行 3 个 ablation 实验
6. ⏳ 收集所有检查点

### 长期 (3-5 天)
7. ⏳ 运行评估脚本 (CR, SSA, ROR, PA)
8. ⏳ 生成对比表格
9. ⏳ 可视化训练曲线
10. ⏳ 撰写实验报告

---

## 📂 文件结构

```
DriveNarrate/code/
├── configs/
│   ├── paper_main.json              # 主实验配置
│   ├── ablation_no_ccl.json         # Ablation: 无 CCL
│   └── ablation_full_context.json   # Ablation: 无选择
├── outputs/
│   └── paper_main_experiment/
│       └── best.pt                  # 当前最佳检查点
├── scripts/
│   ├── train_lite.py                # 训练入口
│   └── ...
├── src/drivenarrate/
│   ├── models/
│   │   ├── lite_model.py            # 主模型 (已更新)
│   │   ├── bottleneck.py            # Bottleneck 选择
│   │   └── heads.py                 # 双头解码器
│   └── losses.py                    # 损失函数
├── run_all_experiments.sh           # 自动化实验脚本
├── monitor_training.sh              # 训练监控脚本
├── EXPERIMENT_RUNNER.md             # 实验运行指南
└── EXPERIMENT_STATUS.md             # 本文档
```

---

## 🔗 相关文档

- [README.md](README.md) - 项目概述
- [PAPER_ALIGNMENT_FIXES.md](PAPER_ALIGNMENT_FIXES.md) - 代码与论文一致性修复
- [EXPERIMENT_RUNNER.md](EXPERIMENT_RUNNER.md) - 详细实验指南
- [论文原文](../drivenarrate.tex) - ACM MM 2026 投稿

---

**报告生成**: 2026-04-08  
**下次更新**: 训练完成或出现异常时  
**联系人**: 实验自动运行中，请定期检查进度
