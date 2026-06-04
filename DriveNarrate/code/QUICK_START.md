# DriveNarrate 实验快速指南

## 🚀 当前状态

✅ **训练已在后台启动**
- 进程 PID: 27560
- 配置文件: `configs/paper_main.json`
- 输出目录: `outputs/paper_main_experiment/`
- 预计完成时间: 6-8 小时

---

## 📊 监控训练

### 方法 1: 实时监控 (推荐)
```bash
./watch_training.sh
```
这会每 10 秒自动刷新训练状态，按 `Ctrl+C` 退出。

### 方法 2: 查看日志
```bash
tail -f outputs/paper_main_experiment/training.log
```

### 方法 3: 检查进度
```bash
./monitor_training.sh
```

---

## 📈 训练进度解读

当你看到这样的输出：
```
[Epoch 01] lr=2.00e-04 temp=1.000 train=3.8350 val=1.4206 (traj=0.7796 exp=0.3523 sp=0.0000 cf=0.9621)
```

各项指标含义：
- `lr`: 当前学习率
- `temp`: Gumbel 温度 (从 1.0 逐渐降到 0.1)
- `train`: 训练集总 loss
- `val`: 验证集总 loss
- `traj`: 轨迹预测 loss (目标: 越低越好)
- `exp`: 解释生成 loss (目标: 越低越好)
- `sp`: 稀疏性 loss (鼓励选择更少的节点)
- `cf`: 反事实一致性 loss (目标: 越低越好)

---

## 🎯 论文预期结果

### Table 2: Main Results

| Method | ADE↓ | FDE↓ | CR↓ | SSA↑ | ROR↑ | PA↑ |
|--------|------|------|-----|------|------|-----|
| **Ours (DriveNarrate)** | **0.356** | **0.771** | **6.2** | **79.5** | **75.1** | **77.3** |
| Ours w/o CCL | 0.362 | 0.786 | 9.6 | 74.3 | 69.8 | 71.5 |
| Full-Context w/o Selection | 0.366 | 0.795 | 13.1 | 68.5 | 63.9 | 66.4 |
| Parallel-Dec. | 0.391 | 0.849 | 17.2 | 61.8 | 56.3 | 59.4 |

---

## 🔬 运行 Ablation 实验

等主实验完成后，依次运行：

### 1. Ours w/o CCL
```bash
nohup python3 scripts/train_lite.py --config configs/ablation_no_ccl.json > outputs/ablation_no_ccl/training.log 2>&1 &
```

### 2. Full-Context w/o Selection
```bash
nohup python3 scripts/train_lite.py --config configs/ablation_full_context.json > outputs/ablation_full_context/training.log 2>&1 &
```

### 3. Parallel Decoder
```bash
nohup python3 scripts/train_lite.py --config configs/paper_main.json --variant parallel > outputs/baseline_parallel/training.log 2>&1 &
```

---

## ⚙️ 管理训练进程

### 查看进程
```bash
ps aux | grep train_lite | grep -v grep
```

### 停止训练
```bash
pkill -f train_lite.py
```

### 查看 GPU 使用
```bash
nvidia-smi
# 或交互式
nvitop
```

---

## 📁 重要文件

```
DriveNarrate/code/
├── configs/
│   ├── paper_main.json              # 主实验配置 ✅
│   ├── ablation_no_ccl.json         # Ablation: 无 CCL
│   └── ablation_full_context.json   # Ablation: 无选择
├── outputs/
│   └── paper_main_experiment/
│       ├── best.pt                  # 最佳模型检查点
│       └── training.log             # 训练日志
├── watch_training.sh                # 实时监控脚本 ⭐
├── monitor_training.sh              # 一次性状态检查
├── run_all_experiments.sh           # 批量运行所有实验
├── EXPERIMENT_RUNNER.md             # 详细实验指南
└── EXPERIMENT_STATUS.md             # 实验状态报告
```

---

## 🔧 常见问题

### Q1: 训练中断了怎么办？
```bash
# 重新启动
nohup python3 scripts/train_lite.py --config configs/paper_main.json > outputs/paper_main_experiment/training.log 2>&1 &
```

### Q2: 如何知道训练是否完成？
查看日志最后几行：
```bash
tail -5 outputs/paper_main_experiment/training.log
```
如果看到所有 24 个 epoch 都完成了，就说明训练结束。

### Q3: GPU 内存不足？
减小 batch size，编辑 `configs/paper_main.json`:
```json
"batch_size": 16  // 从 32 改为 16
```

### Q4: 想使用 VLM 解释头？
```bash
nohup python3 scripts/train_lite.py \
  --config configs/paper_main.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf \
  > outputs/paper_main_experiment_vlm/training.log 2>&1 &
```
**注意**: 需要 >= 16GB GPU 内存

---

## 📊 训练完成后

### 1. 检查最终结果
```bash
tail -30 outputs/paper_main_experiment/training.log
```

### 2. 查看检查点大小
```bash
ls -lh outputs/paper_main_experiment/best.pt
```

### 3. 运行评估 (需要额外脚本)
```bash
# TODO: 实现评估脚本计算 CR, SSA, ROR, PA
python3 scripts/evaluate.py --checkpoint outputs/paper_main_experiment/best.pt
```

---

## ⏱️ 时间估算

| 实验 | 预计时间 | 状态 |
|------|---------|------|
| 主实验 (Ours) | 6-8 小时 | 🟡 运行中 |
| Ablation (3个) | 18-24 小时 | ⏳ 待运行 |
| 评估指标 | 1-2 小时 | ⏳ 待运行 |
| **总计** | **25-35 小时** | |

---

## 💡 提示

1. **定期检查**: 每天检查 2-3 次训练状态即可
2. **保存日志**: 训练完成后备份 training.log
3. **监控 GPU**: 确保 GPU 温度和内存使用正常
4. **中断恢复**: 如果训练中断，可以安全地重新启动

---

## 📞 需要帮助？

查看详细文档：
- [EXPERIMENT_RUNNER.md](EXPERIMENT_RUNNER.md) - 完整实验指南
- [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md) - 实时状态报告
- [PAPER_ALIGNMENT_FIXES.md](PAPER_ALIGNMENT_FIXES.md) - 代码修改说明
- [README.md](README.md) - 项目概述

---

**最后更新**: 2026-04-08  
**训练状态**: 🟡 后台运行中 (PID: 27560)
