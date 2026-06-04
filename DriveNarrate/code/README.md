# DriveNarrate++ Lite Codebase

This directory contains the clean first-party implementation scaffold for the simplified DriveNarrate++ method described in the paper.

## Design goal

Keep the core idea intact while making the codebase small enough to implement and iterate on comfortably:

- `ego / agent / map` tokens only
- lightweight relational encoder
- explicit node-only decision bottleneck
- trajectory and explanation decode from the same selected bottleneck
- counterfactual consistency learning (CCL) via token masking

The code intentionally does **not** depend on the heavy third-party training stacks in the repository-level `third_party/` folder. Those repos remain useful as references for future feature extraction, dataset conversion, or backbone integration.

## Backbone recommendation

If you want the strongest current upstream driving substrate while keeping this project elegant:

1. `DiffusionDrive` first
2. `VADv2` second
3. `VAD v1` only as fallback

Reason:

- `DiffusionDrive` is newer and stronger as a planning substrate.
- `VADv2` is still a solid and relatively easy-to-integrate vectorized family baseline.
- `VAD v1` is now mainly useful for compatibility, debugging, or reproducing older comparisons.

This repository is intentionally built so the DriveNarrate bottleneck and CCL live **above** the upstream driving substrate rather than being hard-wired into any single backbone.

## Package layout

```text
src/drivenarrate/
  config.py              # typed experiment config
  losses.py              # trajectory / language / sparsity / CCL losses
  training.py            # train/eval loops
  data/
    schema.py            # SceneBatch dataclass
    datasets.py          # dummy dataset + JSON dataset + collate
  models/
    relation.py          # lightweight relation-aware encoder
    bottleneck.py        # top-k node selector
    heads.py             # trajectory + explanation heads
    lite_model.py        # full DriveNarrateLite model

configs/
  lite_base.json         # minimal runnable config

scripts/
  train_lite.py          # training entrypoint
```

## Expected sample format

The Lite model consumes pre-extracted scene features rather than raw images. Each sample should provide:

- `ego_features`: `[D_ego]`
- `ego_position`: `[2]`
- `agent_features`: `[N_agent, D_agent]`
- `agent_positions`: `[N_agent, 2]`
- `map_features`: `[N_map, D_map]`
- `map_positions`: `[N_map, 2]`
- `trajectory`: `[T, 2]`
- `explanation_tokens`: `[L]`

This keeps the core model independent from whichever upstream encoder you later decide to use.

## Quick start

```bash
python3 -m pip install -e .
python3 scripts/train_lite.py --config configs/lite_base.json
```

The default config uses a synthetic dummy dataset so the pipeline can be smoke-tested before real data integration.

### Using VLM Explanation Head (Paper-Compliant)

To use the frozen 7B VLM for explanation generation (as specified in the paper):

```bash
python3 scripts/train_lite.py \
  --config configs/lite_base.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf
```

**Note:** The VLM head requires sufficient GPU memory (>=16GB recommended). For testing/debugging, use the default lightweight GRU head.

For real data extraction, prefer the automatic backbone selector:

```bash
python3 scripts/extract_scene_features.py \
  --backbone auto \
  --nuscenes-root /data/nuscenes \
  --backbone-root /workspace/backbone \
  --output-root data_cache/nuscenes_lite/train \
  --split train
```

If the root contains multiple candidates, the selector prefers:

1. `diffusiondrive`
2. `vadv2`
3. `vad`

## How this maps to the paper

- `RelationalSceneEncoder` implements the lightweight scene encoder over ego / agent / map tokens.
- `TopKBottleneckSelector` implements the decision-critical bottleneck with Gumbel-Softmax.
- `TrajectoryHead` and `ExplanationHead` both consume the selected bottleneck.
- `VLMExplanationHead` implements the frozen 7B VLM with trainable prefix projection (paper-compliant).
- `compute_drivenarrate_losses()` implements `L_traj + lambda_1 L_exp + lambda_2 L_sparse + lambda_3 L_cf`.
- Counterfactual perturbation uses **importance-weighted sampling** based on bottleneck relevance scores.

## Paper compliance status

All core components now match the paper specification:

- ✅ Three node types (ego, agent, map) with relation-aware encoding
- ✅ Gumbel-Softmax bottleneck selection with temperature annealing
- ✅ Shared bottleneck for both trajectory and explanation heads
- ✅ **VLM-based explanation head** with frozen LLM backbone (use `--use-vlm` flag)
- ✅ **Importance-weighted counterfactual sampling** (high-relevance tokens more likely masked)
- ✅ Pearson correlation-based CCL loss
- ✅ Matched loss coefficients: λ_1=1.0, λ_2=0.1, λ_3=0.3

## What still needs to be integrated later

- Real nuScenes feature extraction / caching
- Real tokenizer and explanation vocabulary
- Stronger text decoder initialization
- Evaluation metrics from the paper (CR, SSA, ROR, PA)
- Checkpointing / distributed training polish

The important part is that the architectural spine is now clean and owned by this repo.
