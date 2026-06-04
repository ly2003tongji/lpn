# 消融实验和多数据集实验指南

## 📋 实验概述

本指南说明如何运行消融实验（论文表4）和多数据集实验（论文表3）。

---

## 🎯 实验变体

### 论文表4：消融实验 (Ablation Study)

| 变体 | 说明 | 配置 |
|------|------|------|
| **Full model (Ours)** | 完整方法：共享bottleneck + 一致性学习 | `variant: ours` |
| **w/o shared bottleneck** | 两个独立的bottleneck | `variant: w/o_shared_bottleneck` |
| **w/o consistency learning** | 共享bottleneck但无一致性损失 | `variant: w/o_consistency` |
| **Random token masking** | 共享bottleneck + 随机token掩码 | `variant: random_masking` |
| **Separate features** | 无bottleneck，独立投影patch features | `variant: separate_features` |

### 论文表3：多数据集结果

| 数据集 | 类别数 | 配置 |
|--------|--------|------|
| **MVTec AD** | 15类 | `--dataset_type mvtec` |
| **VisA** | 12类 | `--dataset_type visa` |
| **MVTec LOCO** | 5类 | `--dataset_type loco` |

---

## 🚀 快速开始

### 方法1：运行完整实验（推荐）

```bash
cd /mnt/cpfs/prediction/lipeinan/ACM/code

# 运行所有实验（训练 + 评估）
bash run_full_experiments.sh

# 如果只想评估（跳过训练）
SKIP_TRAIN=true bash run_full_experiments.sh

# 如果只想训练（跳过评估）
SKIP_EVAL=true bash run_full_experiments.sh
```

### 方法2：手动运行单个实验

#### 训练单个变体

```bash
# 训练 Ours on MVTec AD
python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    --dataset_type mvtec

# 训练 w/o shared bottleneck on MVTec AD
# 1. 修改 configs/model.yaml 中的 variant 为 "w/o_shared_bottleneck"
# 2. 运行训练
python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    --dataset_type mvtec
```

#### 评估单个变体

```bash
# 评估 Ours on MVTec AD
python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/ours_mvtec/latest.pt \
    --dataset_type mvtec

# 评估 Ours on VisA
python tools/eval.py \
    --dataset configs/dataset_visa.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/ours_visa/latest.pt \
    --dataset_type visa
```

---

## ⚙️ 配置修改

### 修改变体类型

编辑 `configs/model.yaml`：

```yaml
# 可选值:
# - ours (完整方法)
# - mtl_naive (baseline)
# - loc_only (仅定位)
# - w/o_shared_bottleneck (消融)
# - w/o_consistency (消融)
# - random_masking (消融)
# - separate_features (消融)
variant: ours
```

### 修改数据集路径

编辑对应的数据集配置文件：

- MVTec AD: `configs/dataset_mvtec.yaml` → 修改 `root`
- VisA: `configs/dataset_visa.yaml` → 修改 `root`
- MVTec LOCO: `configs/dataset_loco.yaml` → 修改 `root`

---

## 📊 预期结果

### 表4：消融实验 (MVTec AD)

| Method | Pix. AUROC | AUPRO | PCS | GS |
|--------|------------|-------|-----|-----|
| Full model | 97.5 | 93.2 | 93.0 | 78.0 |
| w/o shared bottleneck | 96.4 | 91.7 | 68.0 | 62.0 |
| w/o consistency learning | 96.9 | 92.5 | 72.0 | 66.0 |
| Random token masking | 97.0 | 92.6 | 78.0 | 70.0 |
| Separate features | 96.1 | 91.2 | 63.0 | 59.0 |

### 表3：多数据集结果 (Ours)

| Dataset | PCS | GS | Pix. AUROC | AUPRO |
|---------|-----|-----|------------|-------|
| MVTec AD | 93.0 | 78.0 | 97.5 | 93.2 |
| VisA | 89.0 | 74.0 | 96.4 | 90.5 |
| MVTec LOCO | 82.0 | 68.0 | 93.7 | 85.1 |

---

## 🔍 实验验证要点

### 1. 共享Bottleneck的必要性
- **对比**: Ours vs w/o shared bottleneck
- **预期**: Ours的PCS显著更高 (+25%以上)
- **原因**: 共享bottleneck强制两个分支使用相同证据

### 2. 一致性学习的有效性
- **对比**: Ours vs w/o consistency learning
- **预期**: Ours的PCS和GS都更好
- **原因**: 扰动一致性损失直接优化证据对齐

### 3. Targeted vs Random perturbation
- **对比**: Ours vs random token masking
- **预期**: Ours的PCS更高
- **原因**: 基于重要性的抑制比随机掩码更有效

### 4. Bottleneck结构的重要性
- **对比**: w/o shared bottleneck vs separate features
- **预期**: 有bottleneck的PCS更高
- **原因**: bottleneck提供紧凑的证据表示

### 5. 跨数据集泛化
- **对比**: MVTec AD vs VisA vs LOCO
- **预期**: 
  - MVTec AD效果最好（标准表面缺陷）
  - VisA次之（更多样化）
  - LOCO最低（structural/logical anomalies更难）

---

## 💡 注意事项

### 训练时间估计

| 变体 | 单数据集训练时间 | 三数据集总时间 |
|------|-----------------|---------------|
| ours | ~45分钟 | ~2.25小时 |
| mtl_naive | ~40分钟 | ~2小时 |
| w/o_shared_bottleneck | ~50分钟 | ~2.5小时 |
| w/o_consistency | ~35分钟 | ~1.75小时 |
| random_masking | ~45分钟 | ~2.25小时 |
| separate_features | ~35分钟 | ~1.75小时 |

**总计**: 约12-13小时（6变体 × 3数据集）

### GPU显存占用

- 所有变体: ~3-4GB GPU显存
- batch_size=64 可根据显存调整

### 检查点管理

- 每个checkpoint: ~500MB
- 总存储空间: 6变体 × 3数据集 × 500MB ≈ 9GB

### 调试技巧

1. **验证数据加载**:
```bash
python -c "
from datasets.visa import VisADataset
ds = VisADataset('/path/to/visa', 'test')
print(f'VisA samples: {len(ds)}')
print(f'Sample: {ds[0]}')
"
```

2. **检查模型变体**:
```bash
python -c "
from models.full_model import GroundedDefectModel
model = GroundedDefectModel(
    variant='w/o_shared_bottleneck',
    clip_model='ViT-B-16',
    clip_pretrained='laion400m_e32',
    K=8, r_suppress=2, image_size=224
)
print(f'Variant: {model.variant}')
print(f'Has shared bottleneck: {model.bottleneck is not None}')
print(f'Has separate bottlenecks: {model.bottleneck_loc is not None}')
"
```

3. **查看训练日志**:
```bash
# 实时监控
tail -f outputs/logs/train_ours_mvtec.log

# 查看最终结果
grep "Epoch 120/120" outputs/logs/train_ours_mvtec.log
```

---

## 🐛 常见问题

### Q1: 数据集找不到
```
RuntimeError: No VisA samples found under /path/to/visa
```
**解决**: 检查数据集路径是否正确，VisA需要转换为MVTec格式

### Q2: CUDA Out of Memory
**解决**: 降低 `batch_size` in `configs/train.yaml`

### Q3: PCS值为N/A
**原因**: 某些变体（如loc_only）没有explanation head
**正常**: 这些变体不计算PCS

### Q4: 训练不收敛
**解决**:
- 检查学习率是否合适（默认5e-4）
- 确认CLIP权重正确下载
- 验证数据增强不过强

---

## 📈 结果分析

训练完成后，结果会自动汇总显示。你也可以手动分析：

```bash
# 查看特定变体的评估结果
cat outputs/logs/eval_ours_mvtec.log | grep -E "^\{"

# 比较所有变体
python -c "
import json
from pathlib import Path

variants = ['ours', 'mtl_naive', 'w/o_shared_bottleneck']
for v in variants:
    log = Path(f'outputs/logs/eval_{v}_mvtec.log')
    if log.exists():
        with open(log) as f:
            for line in f:
                if line.startswith('{'):
                    r = json.loads(line)
                    print(f'{v}: PCS={r.get(\"pcs\", 0)*100:.2f}%, GS={r.get(\"gs\", 0)*100:.2f}%')
                    break
"
```

---

## 📝 实验记录模板

建议为每次实验记录以下信息：

```markdown
## 实验: [日期] - [描述]

- 数据集: MVTec AD / VisA / LOCO
- 变体: ours / w/o_xxx
- 随机种子: 42
- 训练epochs: 120
- batch_size: 64
- 结果:
  - Image AUROC: XX.XX%
  - Pixel AUROC: XX.XX%
  - AUPRO: XX.XX%
  - PCS: XX.XX%
  - GS: XX.XX%
- 备注: [观察到的现象、问题等]
```

---

## 🎯 成功标准

实验成功的标志：

1. ✅ Ours的PCS > 0.90 on MVTec AD
2. ✅ w/o shared bottleneck的PCS比Ours低20%以上
3. ✅ w/o consistency learning的PCS比Ours低15%以上
4. ✅ Random masking的PCS比Ours低10%以上
5. ✅ Separate features的PCS最低
6. ✅ 多数据集结果呈现 MVTec AD > VisA > LOCO 的趋势

---

**祝实验顺利！** 🚀
