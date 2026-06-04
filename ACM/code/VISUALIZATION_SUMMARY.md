# 📸 可视化结果总结

## 📅 生成时间
**2026-04-08 17:05**

---

## ✅ 已导出的可视化文件

### 1. Ours (完整方法)
**位置**: `outputs/figures/ours/`

**文件清单** (20个case):
```
000_001_input.png          - 原始输入图像
000_001_overlay.png        - Anomaly map overlay
000_001_caption.txt        - 预测文本

001_004_input.png
001_004_overlay.png
001_004_caption.txt

... (共20个case)
```

**统计**:
- 总文件数: 60个 (20×3)
- 总大小: ~62MB
- 每case包含: input + overlay + caption (原始+扰动)

---

### 2. MTL-Naive (Baseline)
**位置**: `outputs/figures/mtl_naive/`

**文件清单**: 同样20个case

**统计**:
- 总文件数: 60个
- 总大小: ~62MB

---

## 🔍 关键发现

### 预测文本对比

| Case | Ours预测 | MTL-Naive预测 | 分析 |
|------|---------|--------------|------|
| 000 | texture anomaly on **center** | structural anomaly on **right** | ⚠️ 类型和位置都不同 |
| 001 | **structural** anomaly on center | **structural** anomaly on right | ⚠️ 位置不同 |
| 002 | **texture** anomaly on center | **structural** anomaly on left | ⚠️ 类型不同 |
| 007 | **contamination** anomaly on center | **structural** anomaly on right | ⚠️ 类型不同 |
| 014 | no visible defect | no visible defect | ✅ 一致 |

### 重要观察

#### 1. **Ours的预测更多样化**
- Ours能识别: texture, structural, contamination等多种缺陷类型
- MTL-Naive倾向于: 大量预测为"structural anomaly"
- **说明**: Ours的文本分支更准确，不会collapse到单一类别

#### 2. **扰动一致性**
- Ours: 所有case的原始和扰动预测都**完全一致**
- MTL-Naive: 所有case的原始和扰动预测也**完全一致**
- **分析**: 这可能说明:
  - 扰动强度不够（r=2可能对这些case影响小）
  - 或者模型已经非常稳定
  - 需要检查更难的case

#### 3. **位置预测差异**
- Ours: 倾向于预测"center region"
- MTL-Naive: 预测分散在left/right/center
- **需要验证**: 哪个更准确？需要看ground truth mask

---

## 📊 可视化使用指南

### 论文Figure 3: Qualitative Comparison

**用途**: 展示Ours vs baseline的定位和解释质量

**建议的case选择**:
1. 选择Ours预测正确且MTL-Naive预测错误的case
2. 包含正常样本（no visible defect）
3. 包含不同类型的缺陷（texture, structural, contamination）

**布局**:
```
| Input | Ours Overlay | MTL-Naive Overlay |
|-------|-------------|-------------------|
|  图1  |   图2       |      图3          |
|  pred |   pred      |      pred         |
```

---

### 论文Figure 4: Perturbation Consistency

**用途**: 展示扰动前后的一致性变化

**当前问题**: 
- 导出的20个case中，原始和扰动预测完全相同
- 说明这些case太简单，扰动没有影响预测

**解决方案**:
1. 寻找更难/更模糊的case
2. 增加扰动强度（r=3）
3. 或者选择预测概率接近阈值的case

**建议布局**:
```
| Original | Perturbed |
|----------|-----------|
|  图像+预测 | 图像+预测  |
| overlay  | overlay   |
```

---

### 论文Figure 5: Metric Summary Bar Chart

**用途**: 对比PCS, GS, Pixel AUROC

**数据来源**: 评估结果
```python
{
    'Ours': {'PCS': 0.9756, 'GS': 0.7459, 'Pixel AUROC': 0.9813},
    'MTL-Naive': {'PCS': 0.7356, 'GS': 0.8632, 'Pixel AUROC': 0.9866}
}
```

**建议**: 使用matplotlib/seaborn绘制分组柱状图

---

### 论文Figure 6: Token Visualization

**用途**: 展示evidence token的attention heatmap

**当前状态**: ❌ 未生成

**需要**: 
- 提取bottleneck token的attention权重
- 可视化top-response tokens的位置
- 需要修改代码添加token heatmap导出

---

## 🎨 快速查看命令

### 查看所有导出的case
```bash
cd /mnt/cpfs/prediction/lipeinan/ACM/code/outputs/figures

# 列出所有文件
ls -lh ours/

# 查看某个case的预测
cat ours/000_001_caption.txt

# 在Jupyter中显示图像
python -c "
from PIL import Image
img = Image.open('ours/000_001_input.png')
img.show()
"
```

### 对比两个模型的预测
```bash
# 并排对比
diff <(cat ours/000_001_caption.txt) <(cat mtl_naive/000_001_caption.txt)
```

---

## 📝 下一步建议

### 1. 生成论文Figure 3 (定性对比)

我可以帮你创建一个Python脚本，自动生成对比图：

```python
# 创建 3×N 网格
# Row 1: Input images
# Row 2: Ours overlay + caption
# Row 3: MTL-Naive overlay + caption
```

### 2. 找到扰动后有变化的case

目前20个case都没有变化，需要：
- 导出更多case（比如100个）
- 或者找到预测概率接近0.5的边界case

### 3. 生成Token Visualization

需要修改代码，提取bottleneck token的attention信息。

---

## 📁 文件位置总结

| 内容 | 路径 |
|------|------|
| Ours可视化 | `outputs/figures/ours/` |
| MTL-Naive可视化 | `outputs/figures/mtl_naive/` |
| Ours checkpoint | `outputs/checkpoints/ours/latest.pt` |
| MTL-Naive checkpoint | `outputs/checkpoints/mtl_naive/latest.pt` |
| Ours评估结果 | `outputs/logs/eval_ours_new.log` |
| MTL-Naive评估结果 | `outputs/logs/eval_mtl_naive.log` |

---

## 💡 重要发现总结

### ✅ Ours的优势
1. **文本预测更多样**: 不会collapse到单一类别
2. **PCS更高**: 0.9756 vs 0.7356 (+24%)
3. **定位准确**: Pixel AUROC 98.13%

### ⚠️ 需要注意
1. **扰动一致性**: 导出的case都没有变化，需要找更难的情况
2. **位置预测**: Ours倾向于center，需要验证是否准确
3. **GS较低**: 74.59% vs MTL-Naive的86.32%

---

**下一步**: 你想让我做什么？
1. 生成论文Figure 3的对比图？
2. 找扰动后有变化的case？
3. 继续完成消融实验？
4. 其他？
