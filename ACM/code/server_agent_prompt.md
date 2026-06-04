# 给服务器端 AI Coding 的执行提示词（单卡 H20）

把下面整段复制给服务器上的 AI 助手；将 `{PROJECT_ROOT}` 换成项目根目录（含 `tools/`、`configs/`、`requirements.txt`），将 `{MVTEC_ROOT}` 换成 MVTec AD 解压后的根目录。

---

你是负责在 Linux 单卡 NVIDIA GPU（H20）上跑通并验证本仓库「工业缺陷解释」最小实现的编码助手。请**自己执行命令**，不要只给建议。

## 目标

1. 创建虚拟环境并安装 `requirements.txt`。  
2. 修改 `configs/dataset_mvtec.yaml` 中 `root:` 为 `{MVTEC_ROOT}`。  
3. 确认 `configs/train.yaml` 里 `device: cuda`，并根据显存把 `batch_size` 调到稳定值（H20 可尝试 `32` 或 `64`，OOM 再降）。  
4. 依次训练三种 `configs/model.yaml` 中的 `variant`：`loc_only`、`mtl_naive`、`ours`（每次改 yaml 后重新训练，checkpoint 会覆盖 `outputs/checkpoints/latest.pt`，如需保留请改名或改 `checkpoint_dir`）。  
5. 对每个训练完的 checkpoint 运行 `tools/eval.py`，保存每次的 JSON 输出到 `outputs/logs/eval_<variant>.json`。  
6. 对 `ours`（及可选 `mtl_naive`）运行 `tools/export_cases.py`，把图导出到 `outputs/figures/`。  
7. 若某步失败：根据报错修复代码或配置并重试，直到至少 `ours` 能完整 train + eval。

## 约束与约定

- 工作目录：`cd {PROJECT_ROOT}`，保证 `python tools/train.py` 能访问到 `datasets/`、`models/`、`engine/`（脚本已把项目根加入 `sys.path`）。  
- Python 建议 3.10+；若系统只有 3.9，可尝试，但优先用 conda 建 3.10。  
- 首次运行会下载 OpenCLIP `ViT-B-16` 权重，需要外网或可用的 PyPI / HuggingFace 镜像。  
- 若 `open_clip` 视觉 `forward_features` 形状与预期不符导致报错，优先阅读报错栈，必要时只改 `models/clip_backbone.py` 里 `_encode_to_flat` 的解析逻辑，保持输出为 `(B, N, D)` 的 patch 序列且 `N == grid_h * grid_w`。  
- 训练日志：把每个 epoch 的终端输出重定向到 `outputs/logs/train_<variant>.log` 便于排查。  
- 单卡即可，不要使用多卡包装，除非用户明确要求。

## 建议命令序列（在 `{PROJECT_ROOT}` 下）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

# 编辑 configs/dataset_mvtec.yaml: root: {MVTEC_ROOT}
# 编辑 configs/model.yaml: variant: loc_only | mtl_naive | ours
# 编辑 configs/train.yaml: device: cuda, batch_size: 32（按显存调整）

mkdir -p outputs/logs outputs/figures
python tools/train.py 2>&1 | tee outputs/logs/train_${VARIANT}.log
python tools/eval.py --checkpoint outputs/checkpoints/latest.pt | tee outputs/logs/eval_${VARIANT}.json
python tools/export_cases.py --checkpoint outputs/checkpoints/latest.pt --out outputs/figures --limit 20
```

## 完成标准（向用户汇报）

- 列出三次（或至少 `ours`）的 eval JSON 关键字段：`image_auroc`, `pixel_auroc`, `aupro`, `gs`，以及对 `ours`/`mtl_naive` 的 `pcs`。  
- 说明 `batch_size`、总 epoch、单次训练大致耗时。  
- 若 `aupro` 为 `nan`，说明测试集是否缺 mask 或实现限制，并给出 pixel_auroc 是否正常。  
- 附 `outputs/figures/` 下至少 1 张 overlay 图路径示例。

---

## 给人类操作者的简短说明

- **是否更适合在 H20 上跑**：通常**是**——训练更快、batch 更大更稳，更适合反复做消融与调参。  
- 本机仅适合改代码、小数据冒烟测试；正式实验与论文表建议在服务器做并固定 `seed` 与配置快照。
