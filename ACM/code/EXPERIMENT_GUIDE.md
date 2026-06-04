# 实验运行指南

## 📊 当前实验状态

### ✅ 代码修改完成
已与论文完全对齐：
1. ✅ K值: 16 → 8
2. ✅ Explanation Head: MLP → 2层Transformer
3. ✅ loc_loss: Focal+Dice → BCE+Dice
4. ✅ consistency_loss: MSE → L1
5. ✅ PCS评估: 离散文本 → 软模板嵌入

### 🚀 训练进度

**Ours 变体** - 正在训练中 🔄
- 启动时间: 2026-04-08 11:19
- 当前进度: Epoch 4/120 (Stage 1)
- 当前Loss: ~1.40 (下降中)
- GPU使用: ~3GB (NVIDIA H20)
- 预计完成: 约30-60分钟

---

## 📁 目录结构

```
/mnt/cpfs/prediction/lipeinan/ACM/code/
├── outputs/
│   ├── checkpoints/
│   │   └── ours/
│   │       └── latest.pt          # 最新checkpoint
│   ├── logs/
│   │   └── train_ours.log         # 训练日志
│   └── figures/                   # 可视化结果
├── configs/
│   ├── model.yaml                 # 模型配置 (K=8, variant=ours)
│   ├── train.yaml                 # 训练配置 (120 epochs)
│   └── dataset_mvtec.yaml         # 数据集配置
└── tools/
    ├── train.py                   # 训练脚本
    ├── eval.py                    # 评估脚本
    └── export_cases.py            # 可视化导出
```

---

## 🔍 监控训练

### 查看实时日志
```bash
tail -f /mnt/cpfs/prediction/lipeinan/ACM/code/outputs/logs/train_ours.log
```

### 查看GPU使用
```bash
nvidia-smi
# 或
gpuwatch  # 实时监控
```

### 查看进程
```bash
ps aux | grep train.py
```

---

## 📈 训练阶段说明

### Stage 1 (Epoch 1-40): 仅定位
- 损失: L_loc (BCE + Dice)
- λ_cons = 0
- 目标: 学习稳定的空间特征

### Stage 2 (Epoch 41-80): 定位 + 文本
- 损失: L_loc + λ_txt * L_txt
- λ_cons = 0
- 目标: 联合训练解释生成

### Stage 3 (Epoch 81-120): + 一致性学习
- 损失: L_loc + λ_txt * L_txt + λ_cons * L_cons
- λ_cons: 0.1 → 0.3 (线性warmup)
- 目标: 跨模态一致性对齐

---

## 🎯 下一步实验计划

### 完成后立即执行：

1. **评估 Ours 变体**
```bash
cd /mnt/cpfs/prediction/lipeinan/ACM/code
python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/ours/latest.pt
```

2. **训练 MTL-Naive Baseline**
```bash
# 修改配置
python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = 'mtl_naive'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f)
"

python -c "
import yaml
with open('configs/train.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['checkpoint_dir'] = 'outputs/checkpoints/mtl_naive'
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f)
"

# 训练
python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml
```

3. **训练 Loc-Only 变体**
```bash
# 类似步骤2，设置 variant='loc_only'
```

4. **导出可视化**
```bash
python tools/export_cases.py \
    --checkpoint outputs/checkpoints/ours/latest.pt \
    --out outputs/figures/ours \
    --limit 20
```

---

## 📊 预期结果（基于论文）

| Method | Image AUROC | Pixel AUROC | AUPRO | PCS | GS |
|--------|-------------|-------------|-------|-----|-----|
| MTL-Naive | ~98.0 | ~95.8 | ~90.1 | ~0.60 | ~0.62 |
| Ours | ~98.3 | ~97.5 | ~93.2 | ~0.93 | ~0.78 |

**注意**: 实际结果可能因随机种子、硬件等略有差异。

---

## ⚠️ 注意事项

1. **训练时间**
   - 单个变体: 30-60分钟 (120 epochs)
   - 全部3个变体: 1.5-3小时

2. **磁盘空间**
   - 每个checkpoint: ~500MB
   - 训练日志: ~10MB
   - 确保有足够空间

3. **中断恢复**
   - Checkpoint每20个epoch保存一次
   - 如中断，可从latest.pt恢复

4. **多实验并行**
   - 如需同时训练多个变体，需使用不同GPU或队列

---

## 🛠️ 故障排查

### 问题1: CUDA Out of Memory
```bash
# 减小batch_size
# 编辑 configs/train.yaml
batch_size: 32  # 从64改为32
```

### 问题2: 数据集未找到
```bash
# 检查数据集路径
ls -la /mnt/cpfs/prediction/lipeinan/ACM/data/mvtec_ad/

# 编辑 configs/dataset_mvtec.yaml
root: /path/to/your/mvtec_ad
```

### 问题3: 训练卡住
```bash
# 检查进程
ps aux | grep train.py

# 如有僵尸进程，杀掉重启
kill -9 <PID>
```

---

## 📞 快速命令

```bash
# 进入代码目录
cd /mnt/cpfs/prediction/lipeinan/ACM/code

# 查看训练日志
tail -f outputs/logs/train_ours.log

# 查看GPU
nvidia-smi

# 停止训练
pkill -f train.py

# 运行评估
python tools/eval.py --dataset configs/dataset_mvtec.yaml --eval configs/eval.yaml --checkpoint outputs/checkpoints/ours/latest.pt
```

---

## 📝 实验记录

### 实验1: Ours (K=8, Transformer Head)
- **日期**: 2026-04-08
- **状态**: 训练中 🔄
- **配置**: 
  - variant: ours
  - K: 8
  - epochs: 120
  - batch_size: 64
  - lr: 5e-4
- **备注**: 修改后的代码首次运行

---

**最后更新**: 2026-04-08 11:20
