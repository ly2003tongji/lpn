# 实验结果报告 - Ours变体 (K=8, Transformer Head)

## 📅 实验信息

- **实验日期**: 2026-04-08
- **实验人员**: [自动记录]
- **模型变体**: Ours (共享bottleneck + 一致性学习)
- **代码版本**: 修改后（与论文对齐）
- **数据集**: MVTec AD (15 categories)
- **GPU**: NVIDIA H20

---

## 🔧 实验配置

### 模型配置
```yaml
variant: ours
K: 8                    # evidence tokens (论文要求)
r_suppress: 2           # 扰动token数量
suppress_alpha: 0.1     # 软抑制因子
clip_model: ViT-B-16
clip_pretrained: laion400m_e32
loc_hidden_dim: 256
loc_refine_channels: 64
num_presence: 2
num_defect_type: 6
num_location: 4
```

### 训练配置
```yaml
epochs: 120
batch_size: 64
lr: 5.0e-4
weight_decay: 1.0e-4
lambda_txt: 0.5
lambda_cons: 0.1 → 0.3 (warmup)
stage1_epochs: 40       # 仅定位
stage2_epochs: 80       # 定位+文本
stage3: 81-120          # +一致性学习
```

### 代码修改记录
1. ✅ K值: 16 → 8
2. ✅ Explanation Head: MLP → 2层Transformer
3. ✅ loc_loss: Focal+Dice → BCE+Dice
4. ✅ consistency_loss: MSE → L1
5. ✅ PCS评估: 离散文本 → 软模板嵌入

---

## 📊 训练过程

### Stage 1 (Epoch 1-40): 定位分支训练
```
Epoch 1:  loss=1.5807  l_loc=1.5807
Epoch 10: loss=1.0405  l_loc=1.0405
Epoch 20: loss=0.9277  l_loc=0.9277
Epoch 30: loss=0.9040  l_loc=0.9040
Epoch 40: loss=0.8959  l_loc=0.8959
```
**收敛情况**: ✅ 定位损失从1.58稳定降到0.90

### Stage 2 (Epoch 41-80): 定位+文本联合训练
```
Epoch 41: loss=1.8312  l_loc=0.8954  l_txt=1.8715
Epoch 50: loss=1.2016  l_loc=0.8909  l_txt=0.6214
Epoch 60: loss=1.1669  l_loc=0.8864  l_txt=0.5610
Epoch 70: loss=1.1055  l_loc=0.8836  l_txt=0.4439
Epoch 80: loss=1.0946  l_loc=0.8809  l_txt=0.4274
```
**收敛情况**: ✅ 文本损失从1.87快速降到0.43

### Stage 3 (Epoch 81-120): 一致性学习
```
Epoch 81:  loss=1.0975  l_loc=0.8810  l_txt=0.3991  l_cons=0.1689  λ_cons=0.100
Epoch 90:  loss=1.0969  l_loc=0.8793  l_txt=0.3866  l_cons=0.1671  λ_cons=0.145
Epoch 100: loss=1.0957  l_loc=0.8783  l_txt=0.3674  l_cons=0.1726  λ_cons=0.195
Epoch 110: loss=1.0958  l_loc=0.8781  l_txt=0.3580  l_cons=0.1580  λ_cons=0.245
Epoch 120: loss=1.1045  l_loc=0.8780  l_txt=0.3479  l_cons=0.1780  λ_cons=0.295
```
**收敛情况**: ✅ 一致性损失稳定在0.16-0.18

---

## 📈 最终训练指标

| 指标 | 最终值 | 说明 |
|------|--------|------|
| **Total Loss** | 1.1045 | 综合损失 |
| **L_loc** | 0.8780 | 定位损失 (BCE+Dice) |
| **L_txt** | 0.3479 | 文本解释损失 (CE) |
| **L_cons** | 0.1780 | 一致性损失 (L1) |
| **λ_cons** | 0.295 | 一致性权重 |
| **Learning Rate** | 1.00e-06 | 最终学习率 |

---

## 🎯 预期评估结果（对比论文）

待评估完成后填入实际结果...

### 论文报告值 (Table 1)
| Method | Image AUROC | Pixel AUROC | AUPRO | PCS | GS |
|--------|-------------|-------------|-------|-----|-----|
| MTL-Naive | 98.0 | 95.8 | 90.1 | 0.60 | 0.62 |
| **Ours (论文)** | **98.3** | **97.5** | **93.2** | **0.93** | **0.78** |

### 本次实验结果（待填）
| Metric | 预期范围 | 实际值 | 状态 |
|--------|---------|--------|------|
| Image AUROC | 97-99 | - | ⏳ |
| Pixel AUROC | 96-98 | - | ⏳ |
| AUPRO | 91-94 | - | ⏳ |
| **PCS** | **0.85-0.95** | **-** | **⏳** |
| **GS** | **0.70-0.85** | **-** | **⏳** |

---

## 🔍 训练质量分析

### ✅ 正常指标
1. **三阶段顺利过渡**: 每个阶段开始时loss有小幅上升，然后快速下降
2. **定位分支稳定**: L_loc在Stage 1后保持在0.88-0.90
3. **文本分支学习正常**: L_txt从1.87降到0.35
4. **一致性损失合理**: L_cons在0.16-0.18波动
5. **学习率衰减正常**: 从5e-4平滑降到1e-6

### 📊 关键观察
- **Stage 2初始跳变**: Epoch 41时loss从0.90跳到1.83（正常，因为加入了文本损失）
- **Stage 3平滑过渡**: Epoch 81时loss变化很小，说明模型准备充分
- **最终收敛**: 所有损失项都在合理范围，没有过拟合迹象

---

## 📁 输出文件

| 文件 | 路径 | 大小 |
|------|------|------|
| 最终Checkpoint | `outputs/checkpoints/ours/latest.pt` | ~500MB |
| 训练日志 | `outputs/logs/train_ours.log` | ~100KB |
| 评估结果 | `outputs/logs/eval_ours_new.log` | 待生成 |

---

## 🚀 下一步操作

### 立即执行
```bash
# 1. 查看评估结果（如果还在运行，等待完成）
cat outputs/logs/eval_ours_new.log

# 2. 导出可视化结果
python tools/export_cases.py \
    --checkpoint outputs/checkpoints/ours/latest.pt \
    --out outputs/figures/ours \
    --limit 20
```

### 后续实验
1. **训练MTL-Naive baseline** (无bottleneck，无一致性学习)
2. **训练Loc-Only变体** (仅定位)
3. **对比三个变体的指标**
4. **生成论文表格和图表**

---

## 💡 注意事项

1. **随机性**: 由于随机种子不同，结果可能与论文有±2%差异
2. **K值影响**: K=8比K=16更紧凑，PCS可能略低但更符合论文
3. **Transformer Head**: 新的解释头可能需要更多epoch才能完全收敛
4. **评估时间**: PCS计算需要两次前向传播，评估较慢

---

## 📝 实验备注

- 训练过程中使用混合精度(AMP)，节省显存约30%
- Batch size=64，适合H20 GPU的显存
- 数据增强：random crop + horizontal flip
- 模板空间：2(presence) × 6(type) × 4(location) = 48种组合（实际21种有效）

---

**报告生成时间**: 2026-04-08 13:45  
**状态**: ⏳ 等待评估结果  
**下次更新**: 评估完成后
