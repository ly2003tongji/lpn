# DriveNarrate++ Lite 实验指南

这份文档的目标只有一个：

**用最少但最有力的实验，把当前论文推到 ACM MM 可接收的状态。**

默认你在仓库的 `code/` 目录下执行训练与实验脚本。

如果上游 driving substrate 有多个候选，实验优先顺序也默认遵循：

1. `DiffusionDrive`
2. `VADv2`
3. `VAD`

它不是“所有能做的实验列表”，而是：

- 哪些实验必须先做
- 哪些实验最能支撑论文主张
- 哪些实验现在不要做
- 每一组实验到底在回答什么问题

---

## 1. 先说结论：真正必须跑的只有 4 组

如果你的目标是“尽快让论文接近接收稿”，那么第一阶段真正必须跑的实验只有：

1. `Matched-supervision main table`
2. `Core ablation`
3. `Intervention-based faithfulness`
4. `CR metric validation / robustness`

其余的都不是第一优先级。

---

## 2. 论文最终要证明的东西

你这篇论文现在最核心的 claim 只有三个：

### Claim A
`解释和轨迹不一致` 的根源不是语言监督不够，而是两者没有被同一个 decision bottleneck 绑定。

### Claim B
`Decision-Critical Subgraph` 这个显式 bottleneck 比 generic shared latent 更有效。

### Claim C
`CCL` 不是装饰，而是真的让 explanation 和 trajectory 在干预下同步响应。

所以所有实验都必须服务这三个 claim。

---

## 3. 最小实验矩阵

### 3.1 必跑模型

正文第一阶段必须跑的模型建议就这些：

1. `Parallel-Dec.`
2. `Shared-Latent`
3. `Static-Slot`
4. `Full-Context w/o Selection`
5. `Ours w/o CCL`
6. `Ours`

如果时间和资源有限，最小化版本可以只保留：

1. `Parallel-Dec.`
2. `Static-Slot`
3. `Ours w/o CCL`
4. `Ours`

但我更建议你保留完整 6 个，因为：

- `Parallel-Dec.`：说明“完全解耦”有多差
- `Shared-Latent`：说明“只是共享 latent 不够”
- `Static-Slot`：说明“固定瓶颈比动态选择差”
- `Full-Context w/o Selection`：说明“不是有结构就够，选择很关键”
- `Ours w/o CCL`：说明“CCL 是必要的”
- `Ours`：完整方法

---

## 4. 第一优先级：Matched-Supervision Main Table

### 4.1 这张表回答什么问题

它回答论文最危险的问题：

**“你是不是只是因为用了更多 supervision / 更多资源才赢？”**

所以这张表必须是：

- 同一数据
- 同一训练 budget
- 同一 encoder/backbone
- 同一 trajectory supervision
- 同一 explanation supervision

只改变架构。

### 4.2 必报指标

正文主表建议只放：

- `ADE`
- `FDE`
- `CR`
- `SSA`
- `ROR`
- `PA`

其中：

- `CR` 是主指标
- `ADE / FDE` 是 planning 保底
- `SSA / ROR / PA` 是 supporting metrics

### 4.3 你想看到的结果趋势

不是“所有指标都碾压”，而是：

- `Ours` 在 `CR` 上大幅最好
- `Ours` 在 `SSA / ROR / PA` 上明显最好
- `ADE / FDE` 只需要 competitive 或略好

最理想的趋势是：

```text
Parallel-Dec.      最差
Shared-Latent      有改善，但仍明显不够
Static-Slot        比 Shared-Latent 更强
Full-Context       比 Static-Slot 更强或接近
Ours w/o CCL       已经不错
Ours               在 CR 和 intervention 相关指标上明显最好
```

### 4.4 这张表的通过标准

我建议你把这张表的“是否值得继续”标准设成：

- `Ours` 相对 `Parallel-Dec.` 在 `CR` 上至少下降 `30%+`
- `Ours` 相对 `Static-Slot` 在 `CR` 上仍有清楚 margin
- `Ours` 相对 `Ours w/o CCL` 在 `CR` 上有稳定提升
- `ADE / FDE` 不明显退化

如果这四条不成立，论文主线就危险。

---

## 5. 第二优先级：Core Ablation

### 5.1 这张表回答什么问题

它回答：

**“你的提升到底来自哪个核心部件？”**

### 5.2 建议保留的 ablation

建议正文核心消融就保留这几行：

1. `Parallel-Dec.`
2. `Shared-Latent`
3. `Full-Context w/o Selection`
4. `Ours w/o CCL`
5. `Ours`

### 5.3 你要读出的结论

从这张表里必须读出三个很清楚的结论：

1. `Shared-Latent < explicit bottleneck`
2. `Full-Context w/o Selection < selected bottleneck`
3. `Ours w/o CCL < Ours`

如果最后 reviewer 看完还说不清“到底 selection 和 CCL 起了什么作用”，那这张消融就不够好。

### 5.4 最好不要塞回正文的内容

先不要往正文里加：

- relation type ablation
- readout token ablation
- deeper/lighter encoder ablation
- 各种小模块拆零件表

这些只会把方法重新写重。

---

## 6. 第三优先级：Intervention-Based Faithfulness

### 6.1 这组实验回答什么问题

它回答论文最有辨识度的一点：

**“这个 bottleneck 真的在控制 explanation 和 trajectory 吗？”**

### 6.2 必跑内容

你最少要跑：

1. `node masking intervention`
2. `with CCL vs without CCL`

如果资源足够，再加：

3. `edge cut / relation cut`

但第一阶段不是必须。

### 6.3 最关键的图

最关键的是 scatter 图：

- x 轴：trajectory change magnitude
- y 轴：explanation semantic change magnitude
- 比较：`Ours w/o CCL` vs `Ours`

你希望看到：

- `w/o CCL`：散点更散，相关性低
- `Ours`：散点更贴近对角线，相关性显著更强

这张图是你整篇论文最像“高分机制证据”的图。

### 6.4 你要保存的原始信息

跑 intervention 时，不要只存最后统计值。

每次试验都建议保存：

- `sample_id`
- `intervention_type`
- `removed_token_index`
- `delta_traj`
- `delta_exp`
- `explanation_before`
- `explanation_after`

后面做图和 qualitative 都会用到。

---

## 7. 第四优先级：CR Metric Validation

### 7.1 为什么它必须早做

因为 `CR` 是你的主指标。

如果 `CR` 站不稳，这篇论文就算模型再好也会被压分。

### 7.2 必做的最小验证

你至少要做两个：

1. `human agreement`
2. `paraphrase robustness`

### 7.3 Human agreement

建议做法：

- 从 val set 采样 `300~500` 条
- 让人工标注 explanation 和 trajectory 是否冲突
- 和 rule-based CR 对比

最理想结果：

- `kappa >= 0.75`
- `accuracy >= 88%`

### 7.4 Paraphrase robustness

做法：

- 对 explanation 做若干等义改写
- 再算 CR

你希望看到：

- 方法排序基本不变
- `Ours` 不会因为 wording 轻微变化而大幅波动

### 7.5 这一部分的意义

它不是为了加更多实验，而是为了回答 reviewer：

**“为什么我要相信你定义的 CR？”**

---

## 8. 第一阶段先不要做的实验

为了避免你重新掉进“繁重堆砌”的坑里，下面这些先不要做：

### 不要优先做

- 大量 heterogeneous-resource baseline 对比
- 额外 supervision source ablation
- 很多种不同 node / edge 类型对比
- 大语言模型大规模 explanation finetune
- 各种很重的 human preference study
- 很多花哨的 qualitative 拼图
- 大量超参数 sweep

### 为什么

因为这些不会先决定论文成败。

先决定论文生死的是：

- main table
- core ablation
- intervention
- CR validation

---

## 9. 推荐实验执行顺序

### Phase 0: 工程 smoke test

目标：

- 真实数据能读
- 模型能训
- loss 不爆

规模建议：

- `100~500` 个样本

检查项：

- trajectory loss 是否下降
- explanation loss 是否下降
- cf loss 是否有梯度
- top-k selection 是否不是全塌缩

---

### Phase 1: 小规模架构筛选

目标：

- 快速判断 Lite 方法方向是不是对的

规模建议：

- `1k~5k` 个训练样本
- 小 val set

先跑：

1. `Parallel-Dec.`
2. `Ours w/o CCL`
3. `Ours`

如果这三者趋势都不对，就先别扩实验。

---

### Phase 2: 正式 matched-supervision 主实验

目标：

- 生成正文 Table 1

跑：

1. `Parallel-Dec.`
2. `Shared-Latent`
3. `Static-Slot`
4. `Full-Context w/o Selection`
5. `Ours w/o CCL`
6. `Ours`

建议：

- 每个实验至少 `3 seeds`
- 保存 best + last

---

### Phase 3: Intervention experiments

目标：

- 生成正文核心机制图

重点：

- 只比较 `Ours w/o CCL` 和 `Ours`
- 先做 node masking

---

### Phase 4: CR validation

目标：

- 防守主指标

包括：

- human agreement
- paraphrase robustness

---

### Phase 5: Contextual comparison

目标：

- 增加论文完整度

这一步排在后面，因为它不是主 claim。

---

## 10. 每个实验最好记录什么

建议统一记录这些字段：

- `experiment_name`
- `seed`
- `config_path`
- `train_split`
- `val_split`
- `checkpoint_path`
- `ADE`
- `FDE`
- `CR`
- `SSA`
- `ROR`
- `PA`
- `notes`

并整理成一个总表，比如：

```text
results/
  summary.csv
  main_table.csv
  ablation.csv
  intervention.csv
```

这样你后面改论文会非常轻松。

---

## 11. 你真正该追求的结果形态

不是：

- planning 全面碾压
- 指标全部第一
- 实验特别多

而是：

- `CR` 大幅下降
- `SSA / ROR / PA` 明显提升
- `ADE / FDE` 保持 competitive
- `CCL` 的 intervention effect 很清楚

这才符合你论文的动机和方法气质。

---

## 12. 一个很现实的停机线

如果你跑完下面这三组，结果已经很好：

1. `Parallel-Dec.`
2. `Static-Slot`
3. `Ours w/o CCL`
4. `Ours`

并且：

- `Ours` 的 `CR` 优势明显
- `Ours` 的 intervention scatter 明显最好
- `ADE / FDE` 不退化

那么论文其实已经“核心成立”了。

后面再做的实验，主要是补完整性，不是决定生死。

---

## 13. 最后建议

你现在最容易犯的错不是实验不够多，而是：

**在最关键的 4 组实验还没坐实之前，又去扩很多支线。**

所以请严格按这个顺序：

1. 先跑主表
2. 再跑核心消融
3. 再跑 intervention
4. 再做 CR validation
5. 最后才补 broader-context

---

## 14. 你接下来最该做的第一件事

如果你明天就上服务器开跑，我建议第一步不是全套实验，而是：

**先把 `Parallel-Dec.` / `Ours w/o CCL` / `Ours` 在 1k~5k 样本上跑通。**

这三条一旦趋势对了，后面才值得继续扩。

如果你愿意，下一步我可以直接继续帮你写：

- 一份 `RESULT_TRACKING_TEMPLATE.md`
- 或者直接给你设计 `experiments/` 目录结构和命名规范
- 或者继续写真实数据接入脚本
