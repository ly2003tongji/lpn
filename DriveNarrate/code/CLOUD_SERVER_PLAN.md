# DriveNarrate++ Lite 云服务器落地计划

这份文档的目标很直接：

- 你在云服务器上已经有 `VAD`
- 你在云服务器上已经有 `nuScenes`
- 你现在不想做“重系统堆砌”
- 你要把当前论文对应的 **Lite 方法** 先真正跑起来

所以这份计划只做一件事：

**用最省力、最稳、最符合论文当前方法的方式，把本仓库的 Lite 代码接到云服务器已有的 driving backbone 与 nuScenes 上。**

---

## 0. 先说 backbone 选择

如果你不是非要用旧版 VAD，那么当前推荐顺序是：

1. `DiffusionDrive`
2. `VADv2`
3. `VAD v1`

原因很简单：

- `DiffusionDrive` 更新，且更符合 2026 时点的“最新主干”预期
- `VADv2` 仍然是一个稳妥、成熟、并且容易接入的中间选项
- `VAD v1` 现在更适合作为兼容性基线，而不是你项目的长期主干

这份文档下面仍然会大量提到 “VAD”，因为你服务器上已经有它；但从今天开始，工程上请把它理解成：

**“上游 driving substrate 的占位词”**

而不是唯一首选。

代码里已经对应提供了一个统一入口：

```bash
python3 scripts/extract_scene_features.py --backbone auto ...
```

它会按下面的顺序自动选：

1. `diffusiondrive`
2. `vadv2`
3. `vad`

---

## 1. 当前方法对应的代码目标

我们当前论文和代码已经统一到这个版本：

1. `ego / agent / map` 三类 token
2. `lightweight relational encoder`
3. `node-only decision bottleneck`
4. `trajectory head + explanation head` 共享同一个 bottleneck
5. `CCL` 通过 token masking 做 counterfactual consistency

这意味着：

- **不要**在第一版里重写上游主干
- **不要**在第一版里做 event/risk/action-prior 复杂节点
- **不要**在第一版里接很重的 language model finetuning
- **要做的只是：把 backbone / nuScenes 变成我们自己的 scene token 输入**

---

## 2. 当前仓库里已经有的内容

当前 `code/` 目录里已经有一个可运行的 Lite 训练骨架：

- [lite_model.py](/Users/hb40355/Desktop/DriveNarrate/code/src/drivenarrate/models/lite_model.py)
- [datasets.py](/Users/hb40355/Desktop/DriveNarrate/code/src/drivenarrate/data/datasets.py)
- [losses.py](/Users/hb40355/Desktop/DriveNarrate/code/src/drivenarrate/losses.py)
- [training.py](/Users/hb40355/Desktop/DriveNarrate/code/src/drivenarrate/training.py)
- [train_lite.py](/Users/hb40355/Desktop/DriveNarrate/code/scripts/train_lite.py)
- [lite_base.json](/Users/hb40355/Desktop/DriveNarrate/code/configs/lite_base.json)

现在它已经能在 dummy 数据上跑通。

所以接下来你在服务器上真正要做的，不是“从零写模型”，而是：

**把真实 nuScenes + backbone 特征喂给这一套接口。**

---

## 3. 推荐的服务器目录假设

下面是假设的服务器路径，你可以按自己的情况改，但建议保持逻辑一致：

```text
/data/nuscenes
/workspace/backbone
/workspace/DriveNarrate/code
```

建议目录职责如下：

```text
/workspace/DriveNarrate/code
  configs/
  scripts/
  src/
  outputs/
  data_cache/
    nuscenes_lite/
      train/
      val/
```

其中：

- `/data/nuscenes` 放原始 nuScenes 数据
- `/workspace/backbone` 放你当前选中的上游主干工程，例如 DiffusionDrive、VADv2 或 VAD
- `/workspace/DriveNarrate/code` 放我们自己的代码
- `data_cache/nuscenes_lite/` 放我们抽好的 Lite 样本

---

## 4. 最重要的原则：不要直接把 VAD 训练框架改成论文框架

最省力的路线不是把仓库里的上游主干魔改成我们的论文系统。

最省力路线是：

1. 用上游主干的特征提取代码得到场景级特征
2. 把这些特征缓存成我们自己的 Lite 样本格式
3. 用 `code/` 目录里的 `train_lite.py` 训练

原因：

- 上游主干训练栈通常都重，耦合高
- 我们的方法现在已经不是“重系统版”
- 如果直接改 VAD 主训练逻辑，代码量会爆炸
- 如果做成“特征缓存 + 轻模型训练”，你会轻松很多

**结论：backbone 用来产特征，不用来承载整个新方法。**

---

## 5. 真实数据接入的最小方案

### 5.1 你真正需要准备的每个样本

当前 Lite 代码期望每个样本有这些字段：

```python
{
  "ego_features": ...,
  "ego_position": ...,
  "agent_features": ...,
  "agent_positions": ...,
  "map_features": ...,
  "map_positions": ...,
  "trajectory": ...,
  "explanation_tokens": ...
}
```

因此第一版真实接入时，建议你做成：

- `ego_features`: backbone / BEV encoder 对 ego query 的特征
- `agent_features`: 周围目标框或 track query 的特征
- `map_features`: lane / crosswalk / stopline 等 map token 特征
- `trajectory`: nuScenes future ego trajectory
- `explanation_tokens`: 简化后的 explanation token 序列

---

## 6. 第一版最务实的解释文本方案

你现在不要一上来追求很重的 free-form explanation generation。

第一版建议：

- 先做一个 **小词表 explanation tokenizer**
- explanation 先来自：
  - 现有标注文本
  - 模板化生成文本
  - 或你已有的 distilled explanation

例如：

```text
"slowing for pedestrian on the right"
"yielding to crossing pedestrian"
"maintaining speed on clear lane"
```

这样做的好处：

- 先把结构跑通
- explanation head 能训练
- CCL 能成立
- 不会被大语言模型训练拖死

第一版的目标不是“语言最漂亮”，而是：

**让 trajectory 和 explanation 真正共享 bottleneck。**

---

## 7. 我建议的服务器落地顺序

### Stage A: 同步代码

把本仓库同步到服务器：

```bash
rsync -av /local/DriveNarrate/ user@server:/workspace/DriveNarrate/
```

或者直接 git push / git pull。

---

### Stage B: 先做特征缓存，不直接训练

你需要新增一个脚本，做这件事：

```text
nuScenes sample
  -> 读取 backbone / BEV 特征
  -> 取 ego / agent / map 三类 token
  -> 保存成一条 Lite sample
```

建议输出格式：

- 第一版直接用 `.pt`
- 每个 sample 一个文件
- 或者一个 shard 一个 `.pt`

推荐路径：

```text
/workspace/DriveNarrate/code/data_cache/nuscenes_lite/train/
/workspace/DriveNarrate/code/data_cache/nuscenes_lite/val/
```

---

### Stage C: 写自己的 dataset adapter

你需要在这个文件里补真实数据集读取：

- [datasets.py](/Users/hb40355/Desktop/DriveNarrate/code/src/drivenarrate/data/datasets.py)

建议新增一个 dataset：

- `TorchSceneDataset`

它负责：

1. 读取 `.pt` 样本
2. 返回当前 Lite 代码需要的字段

不要把读取 nuScenes 原始表、跑 VAD 推理、组装 token 这些重逻辑都放进 Dataset 的 `__getitem__`。

**正确方式：先离线缓存，再轻量读取。**

---

### Stage D: 先在小子集 smoke test

第一版训练时，不要直接全量 nuScenes。

建议顺序：

1. `100` 个样本
2. `1k` 个样本
3. `train/val` 小切分
4. 再上全量

这样可以先验证：

- 数据格式对不对
- mask 对不对
- token 数量对不对
- CCL 有没有 NaN
- explanation loss 能不能下降

---

### Stage E: 再补评估

在模型能训练后，再补：

1. trajectory metric
2. explanation metric
3. CR
4. intervention analysis

不要在数据还没跑通的时候先堆评估代码。

---

## 8. 最推荐你先写的 3 个文件

如果你上服务器准备开工，我建议你第一批只写这 3 个文件：

### 1. `scripts/extract_scene_features.py`

职责：

- 从 backbone / nuScenes 读取场景
- 导出 ego / agent / map 特征
- 生成 Lite cache

建议默认使用：

```bash
python3 scripts/extract_scene_features.py \
  --backbone auto \
  --nuscenes-root /data/nuscenes \
  --backbone-root /workspace/backbone \
  --output-root /workspace/DriveNarrate/code/data_cache/nuscenes_lite/train \
  --split train
```

### 2. `src/drivenarrate/data/datasets.py`

职责：

- 新增真实 `.pt` 样本读取逻辑

### 3. `configs/lite_nuscenes.json`

职责：

- 指向真实 cache 路径
- 设定真实训练参数

---

## 9. 特征缓存建议格式

建议每个样本保存成：

```python
{
  "sample_id": str,
  "ego_features": FloatTensor[D],
  "ego_position": FloatTensor[2],
  "agent_features": FloatTensor[N_agent, D],
  "agent_positions": FloatTensor[N_agent, 2],
  "map_features": FloatTensor[N_map, D],
  "map_positions": FloatTensor[N_map, 2],
  "trajectory": FloatTensor[T, 2],
  "explanation_text": str,
  "explanation_tokens": LongTensor[L],
}
```

如果你暂时还没有稳定的 `explanation_tokens`，那就先保留：

- `explanation_text`

后面再统一 tokenize。

---

## 10. 对接上游 backbone 时的务实建议

既然服务器已经有 VAD，而且你也可能切到 VADv2 或 DiffusionDrive，那么第一版不要尝试：

- 改 backbone 的 head
- 改 backbone 的训练 loop
- 把 CCL 写进 backbone 原工程
- 把 explanation decoder 塞进 backbone config system

这些都很重。

第一版只做：

- 从 backbone 或其中间表示抽特征
- 在 DriveNarrate 自己的代码里训练 Lite 模型

这条路线最符合你“不喜欢繁重堆砌工作”的要求。

---

## 11. 当前最合理的技术分工

### 上游 backbone 负责

- 视觉 / BEV 场景编码
- 目标级或 query 级特征
- 必要的 map / scene context 表示

### DriveNarrate Lite 负责

- relational encoding
- node selection
- shared bottleneck
- trajectory decoding
- explanation decoding
- CCL

这就是最优雅的边界。

---

## 12. 第一个可交付目标

你在服务器上的第一个目标，不是论文全指标。

而是下面这个最小闭环：

1. 从真实 nuScenes 场景导出 Lite cache
2. 用 `train_lite.py` 在真实 cache 上跑起来
3. 保存 checkpoint
4. 看见 trajectory loss / explanation loss / cf loss 正常变化

只要这四件事成立，整个项目就真正开始了。

---

## 13. 第二个目标

第一个闭环跑通后，再做：

1. explanation tokenizer 稳定化
2. CR evaluator 接入
3. intervention-based validation
4. 小规模真实结果表

---

## 14. 最后建议

当前最好的开发策略不是“大而全”，而是：

**先把 Lite 主干做成一条顺滑的真实数据链路。**

你已经有：

- 论文主线
- Lite 方法
- 本地可运行骨架
- 服务器上的 VAD
- 服务器上的 nuScenes

现在真正缺的只是一层：

**VAD / nuScenes -> Lite cache -> DriveNarrate training**

把这层做好，后面再加什么都轻松。

---

## 15. 你接下来最应该做的事

按优先级：

1. 在服务器上同步这个仓库
2. 写 `extract_scene_features.py`
3. 给 `datasets.py` 增加真实 `.pt` 数据读取
4. 新建 `configs/lite_nuscenes.json`
5. 跑一个 `100~1000` 样本的小训练

如果你愿意，下一步我可以直接继续帮你写：

- `scripts/extract_scene_features.py`

这会是你在云服务器上真正第一份该跑的脚本。
