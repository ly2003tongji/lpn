# Grounded Industrial Defect Explanation

## 最小可验证实现说明

这份文档面向当前论文项目的最小实现版本，目标不是搭一个完整工业系统，而是以尽可能低的复杂度验证论文的核心主张是否成立。

核心原则只有一句话：

> 先做一个能证明 `shared evidence bottleneck + cross-modal consistency learning` 有效的最小闭环，再考虑更复杂的文本生成、更大数据集或更重的系统设计。

---

## 1. 实现目标

当前最小实现需要验证三件事：

1. `shared evidence bottleneck` 比 naive multitask 更能把 anomaly localization 和 defect explanation 绑定到同一证据上。
2. `cross-modal consistency learning` 能让 explanation 在 evidence perturbation 下与 anomaly map 同步变化。
3. 在做到上面两点的同时，异常检测和定位性能保持 competitive，不出现明显崩塌。

如果这三件事成立，这个最小实现就是成功的，已经足够支撑论文主线。

---

## 2. 推荐实现范围

### 2.1 必做

- 只做一个主数据集起步：`MVTec AD`
- 使用 `frozen CLIP ViT-B/16` 提取图像 patch features
- 实现 `K=8 learned evidence tokens`
- 实现 anomaly localization 分支
- 实现 explanation 分支
- 实现 top-response token suppression
- 实现 `L_loc + L_txt + L_cons`
- 实现 `PCS / GS / Pixel AUROC / AUPRO`
- 实现最关键的 baseline 和 ablation

### 2.2 先不要做

- 不要上大语言模型
- 不要做长文本 report generation
- 不要一开始同时支持 `MVTec AD / VisA / LOCO`
- 不要做 retrieval / graph / MoE / reasoning pipeline
- 不要做太多 UI 或 demo 工程化
- 不要追求开放式 defect narration

---

## 3. 最小版本该怎么定义

### 3.1 推荐版本

最稳的最小实现不是“自由文本生成”，而是：

- explanation 分支先预测一个结构化 explanation tuple
- 再把 tuple 渲染成短文本模板

例如输出：

- `presence`: `normal / anomaly`
- `defect_type`: `surface / structural / unknown`
- `coarse_location`: `left / center / right / global`

再渲染为：

- `no visible defect`
- `surface anomaly on left region`
- `structural anomaly near center`

这样做的优点：

- 比真正训练自回归 decoder 更容易收敛
- 更适合当前论文中的 `GS`
- 更容易解释 `PCS`
- 更适合最小实现先验证方法有效

### 3.2 如果想更贴近论文原稿

第二阶段再把 explanation head 换成小型 Transformer decoder。

第一阶段不建议这样做，因为会显著增加调试成本，且不会直接提升论文核心 claim 的验证强度。

---

## 4. 数据集与标注策略

### 4.1 第一阶段只做 MVTec AD

理由：

- 最成熟
- 有 pixel mask
- 最容易构建 anomaly map supervision
- 最容易生成 coarse location supervision
- 最适合先把 pipeline 跑通

### 4.2 每个样本需要准备的内容

对于每个样本，最终需要构造：

- `image`
- `pixel_mask`
- `image_label`
- `text_target`
- `structured_target`

建议格式：

```python
sample = {
    "image": ...,
    "mask": ...,
    "label": 0 or 1,
    "presence": 0 or 1,
    "defect_type": type_id,
    "coarse_location": loc_id,
    "text": "surface anomaly on left region"
}
```

### 4.3 如何构造 defect_type

最小实现不要强行做细粒度工业 defect taxonomy。

建议直接用最稳妥的 3 类：

- `normal`
- `surface_anomaly`
- `unknown_anomaly`

如果后续数据能稳定映射更多类别，再扩展到：

- `scratch`
- `crack`
- `contamination`
- `structural`

但第一阶段不推荐做得太细。

### 4.4 如何构造 coarse_location

根据 anomaly mask 的质心决定：

- 左：`x < 1/3 W`
- 中：`1/3 W <= x < 2/3 W`
- 右：`x >= 2/3 W`

可选加上上下信息：

- upper-left
- upper-right
- lower-left
- lower-right
- center

但如果类别太多，训练会更不稳。最小实现建议先用左右或左右中。

### 4.5 正常样本如何处理

正常样本统一：

- `presence = normal`
- `defect_type = none`
- `coarse_location = global`
- `text = "no visible defect"`

---

## 5. 推荐工程结构

```text
project/
  configs/
    dataset_mvtec.yaml
    model.yaml
    train.yaml
    eval.yaml
  datasets/
    mvtec.py
    transforms.py
    text_templates.py
  models/
    clip_backbone.py
    evidence_bottleneck.py
    localization_head.py
    explanation_head.py
    consistency.py
    full_model.py
  engine/
    trainer.py
    evaluator.py
    losses.py
    metrics.py
  tools/
    train.py
    eval.py
    infer.py
    export_cases.py
  outputs/
    checkpoints/
    logs/
    figures/
```

---

## 6. 模型设计

## 6.1 Backbone

使用：

- `CLIP ViT-B/16`
- 冻结参数
- 只取 image encoder 的 patch tokens

输出：

- `F in R^{B, N, D}`

其中：

- `B`: batch size
- `N`: patch 数量
- `D`: hidden dim

建议：

- 保留 CLS token 之外的 patch token
- patch token 更利于空间定位

---

## 6.2 Shared Evidence Bottleneck

这是整个方法最核心的模块。

实现方式：

- 定义 `K=8` 个可学习 query tokens
- 用 cross-attention 从 CLIP patch tokens 中提取 evidence tokens

输入：

- `F in R^{B, N, D}`

可学习参数：

- `Q in R^{K, D}`

输出：

- `B_tokens in R^{B, K, D}`
- `A in R^{B, K, N}`，attention 权重

伪代码：

```python
Q = repeat(learned_queries, "k d -> b k d", b=B)
B_tokens, attn = cross_attention(query=Q, key=F, value=F)
```

作用：

- 限制 explanation 分支访问的 visual evidence
- 保证 localization 和 explanation 使用同一表示接口

---

## 6.3 Localization Head

目标：

- 从 shared evidence tokens 预测 anomaly map

最简洁实现：

1. 利用 attention 权重把 token response 投回 patch grid
2. 得到 coarse anomaly evidence map
3. reshape 成 patch grid
4. 上采样回图像空间
5. 用轻量 conv refine

推荐实现：

- 1 个线性层计算每个 token 的 anomaly contribution
- token contribution 与 attention map 相乘
- sum over tokens
- bilinear upsample
- 2 到 3 层 conv refinement

输出：

- `M_hat in R^{B, 1, H, W}`

损失：

- `BCE`
- `Dice`

```python
L_loc = L_bce + L_dice
```

---

## 6.4 Explanation Head

### 推荐最小实现

先不要做 token decoder。

直接做三个分类头：

- `presence_head`
- `type_head`
- `location_head`

输入：

- `B_tokens`

做法：

- 对 `B_tokens` 做平均池化或 attention pooling
- 得到一个全局 bottleneck summary
- 分别接三个 MLP classifier

输出：

- `presence_logits`
- `type_logits`
- `location_logits`

训练时：

```python
L_txt = L_presence + L_type + L_location
```

推理时：

把预测结果转成模板文本。

示例：

```python
if presence == "normal":
    text = "no visible defect"
else:
    text = f"{defect_type} anomaly on {coarse_location} region"
```

### 第二阶段升级方案

如果最小实现跑通并且你想更贴论文写法，可以把这块换成：

- 2-layer Transformer decoder
- 小词表
- teacher forcing
- token-level CE

但不建议作为第一阶段。

---

## 7. Cross-Modal Consistency Learning

这是第二核心模块。

### 7.1 Token importance score

需要定义每个 evidence token 的重要性。

推荐最简单版本：

- 用 localization head 中每个 token 对 anomaly map 的总贡献作为 importance

例如：

```python
token_score = anomaly_token_response.sum(dim=spatial_dim)
```

或者：

```python
token_score = attn_to_anomaly_region.mean(dim=patch_dim)
```

### 7.2 Top-response suppression

选择 top-2 evidence tokens：

```python
top_idx = token_score.topk(k=2, dim=1).indices
```

然后对这些 token 做：

- zero mask

或：

- multiply by a small scalar，比如 `0.0` 或 `0.1`

推荐第一版直接设为 0，最清楚。

得到：

- `B_tokens_perturbed`

### 7.3 二次前向

对 perturbed bottleneck 再跑一次：

- localization head
- explanation head

得到：

- `M_hat'`
- `T_hat'`

### 7.4 Consistency target

定义 localization change：

```python
delta_loc = (sum(M_hat) - sum(M_hat_perturbed)) / (sum(M_hat) + eps)
```

### 7.5 Textual change

如果 explanation 是结构化 tuple，最简单做法是：

- 把原 explanation 文本和 perturbed explanation 文本渲染出来
- 用 frozen CLIP text encoder 编码
- cosine distance 作为 `delta_txt`

```python
delta_txt = 1 - cosine(clip_text(text), clip_text(text_perturbed))
```

这样和论文保持一致。

### 7.6 Consistency loss

```python
L_cons = | norm(delta_loc) - norm(delta_txt) |
```

总损失：

```python
L = L_loc + lambda_txt * L_txt + lambda_cons * L_cons
```

---

## 8. 训练策略

### 8.1 强烈推荐分阶段训练

不要从第一个 epoch 就把 consistency loss 开到很大。

推荐三阶段：

#### Stage 1

- 只训练 localization
- 验证 anomaly map 能否稳定输出

#### Stage 2

- 加 explanation head
- 训练 `L_loc + L_txt`

#### Stage 3

- 开 consistency loss
- 训练 `L_loc + L_txt + L_cons`

这样做的好处：

- 训练更稳定
- 更容易定位问题来自哪一部分

### 8.2 参数建议

初始建议：

- `K = 8`
- `r = 2`
- `lambda_txt = 1.0`
- `lambda_cons = 0.2`

如果发现 consistency 压得太狠：

- 把 `lambda_cons` 降到 `0.05 ~ 0.1`

### 8.3 数据增强

最小实现只做轻量增强：

- resize
- random crop
- horizontal flip

不要搞过强增强，否则 coarse location text supervision 会变乱。

---

## 9. Baseline 设计

最小论文验证至少需要 3 个模型：

### 9.1 Loc-only

- CLIP backbone
- localization head
- 无 explanation

作用：

- 给 anomaly localization 上限 / 参考

### 9.2 MTL-Naive

- shared CLIP backbone
- localization head
- explanation head
- 无 shared evidence bottleneck
- 无 consistency loss

作用：

- 回答“这是不是普通 multitask 就够了”

### 9.3 Ours

- shared evidence bottleneck
- localization head
- explanation head
- top-response suppression
- consistency loss

作用：

- 核心方法

---

## 10. 指标实现

## 10.1 Detection / Localization

至少做：

- `Pixel AUROC`
- `AUPRO`

可选：

- `Image AUROC`

## 10.2 PCS

定义：

```python
PCS = 1 - | norm(delta_loc) - norm(delta_txt) |
```

对测试集求平均。

这是论文的主指标。

## 10.3 GS

最小实现下，GS 可以做成规则分数：

- presence 对不对
- type 对不对
- location 对不对

例如：

```python
GS = 0.4 * presence_acc + 0.3 * type_acc + 0.3 * location_acc
```

如果 normal 样本：

- 只看 presence 和 text 是否为 no-defect 模板

注意：

- GS 只是辅助指标
- 不要把它当论文唯一证据

---

## 11. 关键可视化

最小实现至少要导出以下内容：

### 11.1 Qualitative comparison

导出：

- input image
- predicted anomaly map
- predicted explanation

用于对比：

- `MTL-Naive`
- `Ours`

### 11.2 Perturbation case study

导出：

- original map / text
- perturbed map / text

展示：

- suppression 后 map 变弱
- explanation 也同步变保守

### 11.3 Evidence token visualization

导出：

- token attention heatmaps
- top-response tokens
- suppression mask

这是论文 Figure 6 的关键材料。

---

## 12. 实验顺序

推荐按这个顺序推进：

### Step 1

只做 `MVTec AD` 数据读取和 mask supervision。

完成标准：

- dataloader 正常
- mask 对齐无问题

### Step 2

实现 `CLIP + bottleneck + localization head`。

完成标准：

- anomaly map 可以学起来
- pixel AUROC 不至于异常低

### Step 3

实现结构化 explanation head。

完成标准：

- 能稳定输出 `no visible defect`
- anomaly 样本能输出合理 coarse location

### Step 4

实现 top-2 token suppression 和 second forward。

完成标准：

- perturbation 后 map 有变化
- explanation 也会变化

### Step 5

实现 `PCS / GS`。

完成标准：

- evaluation pipeline 稳定
- 每次跑结果一致

### Step 6

实现 `MTL-Naive` baseline。

完成标准：

- 可以与 ours 做同一套比较

### Step 7

导出 qualitative 和 perturbation cases。

完成标准：

- 有足够论文图素材

---

## 13. 可能的失败模式

### 13.1 explanation 一直输出模板常数

原因：

- text supervision 太弱
- localization signal太强，text head 学会偷懒

解决：

- 降低 normal 样本比例偏置
- 提高 anomaly explanation loss 权重
- 先做简单三分类，再逐步扩展

### 13.2 consistency loss 导致整体性能下降

原因：

- consistency 开太早
- `lambda_cons` 太大

解决：

- 分阶段训练
- 先 warm up 再加 `L_cons`
- 降低权重

### 13.3 token suppression 没有效果

原因：

- token importance 定义不对
- localization branch 没真正依赖 bottleneck

解决：

- 明确用 localization token response 排名
- 检查 token attention 是否真聚焦 anomaly region

### 13.4 GS 很高但 qualitative 很差

原因：

- 模板太简单
- 规则分数太宽松

解决：

- 保持 GS 只做辅助
- 重点看 PCS 和 perturbation cases

---

## 14. 最小实现完成的判断标准

你可以认为“最小实现成功”当且仅当：

1. `Ours` 的 `PCS` 明显高于 `MTL-Naive`
2. `Ours` 的 `GS` 有方向性提升
3. `Ours` 的 `Pixel AUROC / AUPRO` 没有明显崩塌
4. 你能导出至少 5 到 10 个有说服力的 perturbation case
5. token visualization 能看出 shared bottleneck 真在关注 defect region

只要这 5 点成立，论文主线就已经被最小实现验证了。

---

## 15. 第二阶段扩展路线

当最小实现跑通之后，再考虑这些扩展：

- 从 `MVTec AD` 扩到 `VisA`
- 加 `MVTec LOCO` 验证 structural / logical anomaly
- explanation head 从 tuple classifier 升级为 Transformer decoder
- 加更细的 defect type
- 做更完整的 sensitivity / ablation

注意：

这些都应在最小闭环成功后再做，不应一开始就一起推进。

---

## 16. 建议时间安排

### 第 1 周

- 数据集处理
- localization baseline
- bottleneck 跑通

### 第 2 周

- explanation head
- consistency loss
- PCS / GS

### 第 3 周

- MTL-Naive
- ablation
- qualitative export

### 第 4 周

- 稳定训练
- 选图
- 产出论文真实结果

---

## 17. 最后建议

对于这篇论文，最优实现策略不是“复杂”，而是“干净”。

你真正需要的是一个：

- 变量少
- 可复现
- 易消融
- 能直接支撑 `PCS + perturbation + bottleneck visualization`

的最小验证系统。

如果实现时必须二选一，优先级永远是：

1. `PCS` 能否稳定测出来
2. perturbation 前后 map/text 是否真的同步变化
3. baseline 和 ablation 是否公平
4. 文本生成是否更自然

也就是说，这个项目首先是一个“evidence-coupling 验证系统”，其次才是一个“工业解释生成系统”。
