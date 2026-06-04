# 消融实验和多数据集实现总结

## ✅ 完成的工作

### 1. 消融实验变体实现 (论文表4)

已在 `models/full_model.py` 中实现4个消融变体：

| 变体 | 代码实现 | 说明 |
|------|---------|------|
| **w/o shared bottleneck** | `_forward_separate_bottlenecks()` | 两个独立的bottleneck模块，分别用于定位和解释分支 |
| **w/o consistency learning** | `_forward_ours(..., apply_perturbation=False)` | 与ours相同架构，但训练时不应用一致性损失 |
| **random masking** | `_forward_ours(..., use_random_masking=True)` + `_random_mask()` | 使用随机token掩码替代基于重要性的抑制 |
| **separate features** | `_forward_separate_features()` | 无bottleneck，两个分支使用独立投影的patch features |

#### 关键实现细节

**w/o shared bottleneck**:
```python
# 两个独立的bottleneck
self.bottleneck_loc = EvidenceBottleneck(d, K=K)
self.bottleneck_txt = EvidenceBottleneck(d, K=K)
# 扰动时只扰动定位分支，解释分支不受影响
```

**w/o consistency learning**:
```python
# 架构与ours完全相同
# 但在trainer.py中强制stage <= 2，不进入一致性学习阶段
if variant == "w/o_consistency":
    stage = min(stage, 2)
```

**random masking**:
```python
def _random_mask(self, tokens):
    # 随机选择r个token进行抑制，而非基于重要性
    indices = torch.randperm(k, device=tokens.device)[:r]
```

**separate features**:
```python
# 定位头直接使用patch features
mask_logits = self.loc_head(patches)
# 解释头使用独立投影
txt_features = self.txt_feature_proj(patches)
pl, tl, ll = self.exp_head(txt_features)
```

---

### 2. 多数据集支持 (论文表3)

创建了三个数据集类：

| 数据集 | 文件 | 类别数 | 特点 |
|--------|------|--------|------|
| **MVTec AD** | `datasets/mvtec.py` | 15类 | 标准工业缺陷数据集 |
| **VisA** | `datasets/visa.py` | 12类 | 更多样化的工业场景 |
| **MVTec LOCO** | `datasets/mvtec_loco.py` | 5类 | 包含structural和logical anomalies |

#### 数据集特性

**VisA数据集**:
- 目录结构: `Images/Normal`, `Images/Anomaly`, `Annotations/PixelLevel`
- 使用类别特定的defect type映射 (VISA_CATEGORY_DEFECT_MAP)
- 从good样本中划分train/val/test

**MVTec LOCO数据集**:
- 包含logical anomalies（需要推理的缺陷）
- 类别: breakfast_box, juice_bottle, pushpins, screw_bag, splicing_connectors
- 与MVTec AD相同的目录结构

#### 统一接口

所有数据集类提供相同的接口：
```python
dataset = DatasetClass(
    root="/path/to/data",
    split="train",  # or "test", "val"
    image_size=224,
    categories=None,  # None = all categories
    train=True,
    protocol="supervised_test_split",
    train_ratio=0.6,
    val_ratio=0.2,
    seed=42,
)
```

---

### 3. 训练和评估流程更新

#### train.py
- 添加 `--dataset_type` 参数: `mvtec`, `visa`, `loco`
- 根据数据集类型动态导入相应的Dataset类

#### trainer.py
- 支持多数据集: 根据`dataset_type`参数选择数据集类
- 支持所有消融变体的训练逻辑
- `w/o_consistency`变体限制在stage 1-2

#### eval.py
- 添加 `--dataset_type` 参数
- 支持评估所有变体和数据集组合

#### evaluator.py
- 动态导入数据集类
- 支持计算所有变体的PCS（除了loc_only）

---

### 4. 实验脚本

#### run_full_experiments.sh
完整实验自动化脚本：
- 训练6个变体 × 3个数据集 = 18个实验
- 自动评估所有实验
- 生成表3和表4的结果汇总

用法：
```bash
# 完整运行
bash run_full_experiments.sh

# 跳过训练（仅评估）
SKIP_TRAIN=true bash run_full_experiments.sh

# 跳过评估（仅训练）
SKIP_EVAL=true bash run_full_experiments.sh
```

#### test_ablation_variants.sh
快速验证脚本：
- 仅使用10个epoch训练
- 仅MVTec AD数据集
- 用于验证所有变体是否可以正常运行

---

## 📁 新增/修改的文件

### 新增文件
```
code/
├── datasets/
│   ├── visa.py                    # VisA数据集类
│   └── mvtec_loco.py              # MVTec LOCO数据集类
├── configs/
│   └── dataset_loco.yaml          # LOCO数据集配置
├── run_full_experiments.sh        # 完整实验脚本
├── test_ablation_variants.sh      # 快速验证脚本
└── EXPERIMENT_GUIDE_NEW.md        # 实验指南
```

### 修改文件
```
code/
├── models/
│   └── full_model.py              # 添加4个消融变体实现
├── engine/
│   ├── trainer.py                 # 支持多数据集和消融变体
│   └── evaluator.py               # 支持多数据集和消融变体
├── tools/
│   ├── train.py                   # 添加--dataset_type参数
│   └── eval.py                    # 添加--dataset_type参数
```

---

## 🎯 使用方法

### 快速验证（推荐先运行）

```bash
cd /mnt/cpfs/prediction/lipeinan/ACM/code

# 验证所有消融变体是否可以正常运行（10 epochs）
bash test_ablation_variants.sh
```

### 完整实验

```bash
# 运行所有实验（约12-13小时）
bash run_full_experiments.sh

# 或者分步运行
# 1. 仅训练
SKIP_EVAL=true bash run_full_experiments.sh

# 2. 训练完成后评估
SKIP_TRAIN=true bash run_full_experiments.sh
```

### 手动运行单个实验

```bash
# 训练 w/o shared bottleneck on MVTec AD
python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = 'w/o_shared_bottleneck'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f)
"

python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    --dataset_type mvtec

# 评估
python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/w/o_shared_bottleneck_mvtec/latest.pt \
    --dataset_type mvtec
```

---

## 📊 预期输出

### 表4输出格式
```
表 4: 消融实验 (MVTec AD)
----------------------------------------------------------------------------------------------------
Method                    | Pix AUROC  | AUPRO  | PCS    | GS
----------------------------------------------------------------------------------------------------
Ours                      | 97.50      | 93.20  | 93.00  | 78.00
MTL-Naive                 | 95.80      | 90.10  | 60.00  | 62.00
w/o Shared Bottleneck     | 96.40      | 91.70  | 68.00  | 62.00
w/o Consistency           | 96.90      | 92.50  | 72.00  | 66.00
Random Masking            | 97.00      | 92.60  | 78.00  | 70.00
Separate Features         | 96.10      | 91.20  | 63.00  | 59.00
```

### 表3输出格式
```
表 3: 多数据集结果 (Ours)
----------------------------------------------------------------------------------------------------
Dataset       | PCS    | GS     | Pix AUROC  | AUPRO  | Img AUROC
----------------------------------------------------------------------------------------------------
MVTec AD      | 93.00  | 78.00  | 97.50      | 93.20  | 98.38
VisA          | 89.00  | 74.00  | 96.40      | 90.50  | 97.20
MVTec LOCO    | 82.00  | 68.00  | 93.70      | 85.10  | 95.50
```

---

## ⚠️ 重要注意事项

### 1. 数据集准备

确保三个数据集都已正确下载和准备：

```bash
# 检查数据集路径
ls /mnt/cpfs/prediction/lipeinan/ACM/data/mvtec_ad
ls /mnt/cpfs/prediction/lipeinan/ACM/data/visa  # 或转换后的路径
ls /mnt/cpfs/prediction/lipeinan/ACM/data/mvtec_loco
```

如果VisA数据集未转换为MVTec格式，需要先转换。

### 2. 存储空间

- 每个checkpoint: ~500MB
- 总需求: 18个实验 × 500MB ≈ 9GB
- 日志文件: ~100MB

### 3. 训练时间

| 配置 | 单实验时间 | 总时间 |
|------|-----------|--------|
| 6变体 × 3数据集 × 120 epochs | ~40-50分钟 | ~12-13小时 |

### 4. GPU显存

- 默认batch_size=64需要~3-4GB显存
- 如果显存不足，降低batch_size

### 5. 随机种子

所有实验使用固定种子42以确保可复现性。

---

## 🔍 验证清单

运行实验前，确认以下事项：

- [ ] 三个数据集都已正确准备
- [ ] 配置文件中的数据集路径正确
- [ ] 有足够的磁盘空间（至少15GB）
- [ ] GPU显存充足（至少4GB）
- [ ] 已运行快速验证脚本确认所有变体正常
- [ ] Python环境已安装所有依赖

---

## 📝 下一步

1. **运行快速验证**:
```bash
bash test_ablation_variants.sh
```

2. **检查验证结果**:
- 所有6个变体都应正常训练和评估
- 查看输出确认没有错误

3. **准备数据集**:
- 确认VisA和LOCO数据集路径正确
- 如有需要，更新配置文件

4. **运行完整实验**:
```bash
bash run_full_experiments.sh
```

5. **分析结果**:
- 查看终端输出的汇总表
- 检查日志文件中的详细指标
- 与论文表3和表4对比

---

## 🐛 故障排除

### 问题1: 找不到数据集
```
RuntimeError: No VisA samples found under /path
```
**解决**: 检查并更新`configs/dataset_visa.yaml`中的`root`路径

### 问题2: CUDA Out of Memory
**解决**: 在`configs/train.yaml`中降低`batch_size`

### 问题3: 某个变体训练失败
**解决**: 
- 检查日志文件: `outputs/logs/train_<variant>_<dataset>.log`
- 确认变体名称拼写正确（使用下划线而非空格）

### 问题4: PCS显示N/A
**原因**: `loc_only`变体没有explanation head，不计算PCS
**正常**: 这是预期行为

---

## 📚 相关文档

- [EXPERIMENT_GUIDE_NEW.md](file:///mnt/cpfs/prediction/lipeinan/ACM/code/EXPERIMENT_GUIDE_NEW.md) - 详细实验指南
- [implementation_guide.md](file:///mnt/cpfs/prediction/lipeinan/ACM/code/implementation_guide.md) - 实现指南
- [ABLATION_PROGRESS.md](file:///mnt/cpfs/prediction/lipeinan/ACM/code/ABLATION_PROGRESS.md) - 消融实验进度

---

**实现完成时间**: 2026-04-09  
**实现者**: AI Assistant  
**状态**: ✅ 完成并准备测试
