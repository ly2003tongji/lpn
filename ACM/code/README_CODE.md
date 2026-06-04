# 最小可验证实现（MVTec AD）

本目录代码对应 `implementation_guide.md`：冻结 CLIP ViT-B/16、共享证据瓶颈（`ours`）、`MTL-Naive` 与 `loc_only`、结构化解释头、一致性损失（可微模板软嵌入）、训练三阶段与评估指标（Image/Pixel AUROC、近似 AUPRO、PCS、GS）。

## 环境

```bash
cd /path/to/acm-mm
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

首次运行会从 OpenCLIP 拉取 `ViT-B-16` 权重，需联网。

## 数据

在 `configs/dataset_mvtec.yaml` 将 `root` 设为 MVTec AD 根目录（含 `bottle/`, `cable/`, … 子目录）。

## 训练

```bash
python tools/train.py --dataset configs/dataset_mvtec.yaml --model configs/model.yaml --train configs/train.yaml
```

在 `configs/model.yaml` 中设置 `variant: ours | mtl_naive | loc_only`。

权重默认写入 `outputs/checkpoints/latest.pt`。

## 评估

```bash
python tools/eval.py --dataset configs/dataset_mvtec.yaml --eval configs/eval.yaml --checkpoint outputs/checkpoints/latest.pt
```

输出 JSON 含 `image_auroc`, `pixel_auroc`, `aupro`, `gs`；`ours` / `mtl_naive` 另含 `pcs`。

## 导出可视化

```bash
python tools/export_cases.py --checkpoint outputs/checkpoints/latest.pt --out outputs/figures --limit 12
```

## 说明

- **AUPRO**：`engine/aupro.py` 为基于连通域的近似实现，与官方脚本数值可能略有差异；作趋势与消融即可。
- **CLIP 特征形状**：若升级 `open-clip-torch` 后训练报错，请在 `models/clip_backbone.py` 中按实际 `forward_features` 输出调整展平逻辑。
- **论文表中的数值**：需以你本地训练结果为准；本仓库不提供预训练权重。
