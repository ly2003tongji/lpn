# 🔬 消融实验进度跟踪

## 📅 实验计划

本次消融实验包含3个变体，用于验证论文核心设计选择的有效性。

---

## 🎯 实验变体

### 1. Ours (完整方法) ✅ 已完成
- **配置**: 共享bottleneck + 一致性学习
- **K值**: 8
- **Explanation Head**: 2层Transformer
- **状态**: ✅ 训练完成，评估完成
- **结果**:
  - Image AUROC: **98.38%**
  - Pixel AUROC: **98.13%**
  - AUPRO: 66.68%
  - **PCS: 97.56%** ⭐
  - **GS: 74.59%**

### 2. MTL-Naive (Baseline) 🔄 训练中
- **配置**: 无bottleneck，无一致性学习
- **说明**: 直接使用CLIP patch features，两个分支独立
- **目的**: 验证bottleneck和一致性学习的必要性
- **状态**: 🔄 训练中 (Epoch 2/120)
- **预期结果** (基于论文):
  - PCS: ~0.60
  - GS: ~0.62
  - Pixel AUROC: ~95.8%

### 3. Loc-Only (仅定位) ⏳ 待开始
- **配置**: 共享bottleneck，但无explanation head
- **目的**: 验证纯定位性能，作为upper bound参考
- **状态**: ⏳ 等待MTL-Naive完成后开始
- **预期**: 定位性能应略高于Ours（因为没有多任务干扰）

---

## ⏱️ 时间估计

| 变体 | 训练时间 | 评估时间 | 状态 |
|------|---------|---------|------|
| Ours | ~45分钟 | ~5分钟 | ✅ 完成 |
| MTL-Naive | ~45分钟 | ~5分钟 | 🔄 训练中 |
| Loc-Only | ~35分钟 | ~3分钟 | ⏳ 待开始 |
| **总计** | **~2小时** | **~13分钟** | |

---

## 📊 预期对比表格

### 主要结果 (Table 1)

| Method | Image AUROC | Pixel AUROC | AUPRO | PCS | GS |
|--------|-------------|-------------|-------|-----|-----|
| **Ours** | **98.38** | **98.13** | **66.68** | **97.56** | **74.59** |
| MTL-Naive | ~98.0 | ~95.8 | ~90.1 | ~60.0 | ~62.0 |
| Loc-Only | - | ~98.5 | ~93.5 | N/A | N/A |

*注: MTL-Naive和Loc-Only为预期值，待实验完成后填入实际值*

### 消融分析 (Table 3)

| Variant | Pixel AUROC | AUPRO | PCS | GS | 说明 |
|---------|-------------|-------|-----|-----|------|
| Full model | 98.13 | 66.68 | 97.56 | 74.59 | 完整方法 |
| w/o shared bottleneck | - | - | ~68.0 | ~62.0 | 独立bottleneck |
| w/o consistency | - | - | ~72.0 | ~66.0 | 无一致性学习 |
| Separate features | - | - | ~63.0 | ~59.0 | 无bottleneck |

---

## 🔍 关键验证点

### 1. 共享Bottleneck的必要性
**对比**: Ours vs MTL-Naive
- **预期**: Ours的PCS显著高于MTL-Naive (+30%以上)
- **原因**: 共享bottleneck强制两个分支使用相同证据

### 2. 一致性学习的有效性
**对比**: Ours vs (理论上的)w/o consistency
- **预期**: Ours的PCS更高，GS也更好
- **原因**: 扰动一致性损失直接优化证据对齐

### 3. 定位性能保持
**对比**: Ours vs Loc-Only
- **预期**: Loc-Only的Pixel AUROC略高(+0.5%)
- **原因**: 多任务学习有轻微干扰，但换来了解释能力

---

## 🚀 快速命令

### 监控训练进度
```bash
# 查看MTL-Naive训练
tail -f outputs/logs/train_mtl_naive.log

# 查看所有训练进程
ps aux | grep train.py | grep -v grep
```

### 手动评估
```bash
# 评估MTL-Naive
python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/mtl_naive/latest.pt

# 评估Loc-Only
python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/loc_only/latest.pt
```

### 运行完整流程
```bash
# 自动运行所有实验（如果还没开始）
bash run_ablation.sh

# 如果只想评估（跳过训练）
SKIP_TRAIN=true bash run_ablation.sh
```

---

## 📝 实验记录

### 2026-04-08 13:49
- ✅ Ours训练完成 (120 epochs)
- ✅ Ours评估完成
- 🔄 MTL-Naive开始训练
- ⏳ Loc-Only等待中

### 2026-04-08 11:20
- ✅ Ours开始训练
- 配置: K=8, Transformer head, BCE+Dice, L1 consistency

---

## 💡 注意事项

1. **训练顺序**: 
   - MTL-Naive正在训练
   - 完成后手动启动Loc-Only（或修改脚本自动运行）

2. **资源监控**:
   - 每个训练占用~3GB GPU显存
   - 确保有足够磁盘空间（每个checkpoint~500MB）

3. **结果验证**:
   - 如果MTL-Naive的PCS > 0.70，可能有问题（应该~0.60）
   - 如果Ours的PCS < 0.85，需要检查一致性损失实现

4. **时间管理**:
   - 预计全部完成需要1-2小时
   - 可以先去做其他事情，训练在后台运行

---

## 📈 实时更新

**最后更新**: 2026-04-08 13:50  
**当前状态**: MTL-Naive训练中 (Epoch 2/120)  
**下次更新**: MTL-Naive训练完成后

---

## 🎯 成功标准

实验成功的标志：
1. ✅ Ours的PCS > 0.90 (已达到: 0.9756)
2. ⏳ MTL-Naive的PCS ~0.60 (验证gap存在)
3. ⏳ Ours vs MTL-Naive的PCS gap > 0.30
4. ⏳ 所有变体定位性能相近 (Pixel AUROC差异<3%)

---

**保持耐心，好的实验需要时间！** ⏰
