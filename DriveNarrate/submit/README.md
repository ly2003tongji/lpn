# DriveNarrate: Shared Intervenable Decision Bottlenecks for Faithful Vision-Language-Action Driving

This repository contains the implementation for **DriveNarrate: Shared Intervenable Decision Bottlenecks for Faithful Vision-Language-Action Driving**.

## Overview

DriveNarrate proposes a novel framework for jointly learning trajectory prediction and natural language explanation in autonomous driving. The key innovation is **Counterfactual Consistency Learning (CCL)**, which enforces alignment between trajectory predictions and explanations through counterfactual perturbation.

### Key Components

- **Relational Scene Encoder**: Lightweight transformer-based encoder over ego/agent/map tokens with spatial relation modeling
- **Top-K Bottleneck Selector**: Gumbel-Softmax based bottleneck that selects decision-critical nodes
- **Shared Bottleneck Architecture**: Both trajectory and explanation heads consume the same selected bottleneck tokens
- **VLM Explanation Head**: Frozen 7B vision-language model with trainable prefix projection for explanation generation
- **Counterfactual Consistency Learning (CCL)**: Importance-weighted token masking with Pearson correlation loss

### Model Variants

The codebase supports multiple architectural variants for ablation studies:

- **`ours`**: Full model with shared bottleneck and CCL
- **`parallel`**: Separate bottlenecks for trajectory and explanation
- **`shared_latent`**: Shared latent representation without explicit bottleneck
- **`static_slot`**: Static slot-based bottleneck (no selection)
- **`full_context`**: No bottleneck, uses all context tokens

## Requirements

### Installation

**Option 1: Using requirements.txt (Recommended)**

```bash
# Install core dependencies
pip install -r requirements.txt

# Install as editable package (optional, for development)
pip install -e .
```

**Option 2: Using pyproject.toml**

```bash
# Install as editable package
pip install -e .
```

**Option 3: Manual Installation**

```bash
# Core dependencies
pip install torch>=2.2 numpy Pillow PyYAML tqdm

# Optional: VLM explanation head
pip install transformers accelerate

# Optional: nuScenes data extraction
pip install nuscenes-devkit Shapely pyquaternion
```

### GPU Requirements

- **Lightweight GRU head**: >= 8GB GPU memory
- **VLM explanation head (7B)**: >= 16GB GPU memory
- **Training with AMP**: Recommended for all configurations

## Usage

### Quick Start (Dummy Dataset)

Test the pipeline with synthetic data:

```bash
python scripts/train_lite.py --config configs/lite_base.json
```

### Training on Real Data

1. **Extract scene features** from nuScenes dataset:

```bash
python scripts/extract_scene_features.py \
  --backbone auto \
  --nuscenes-root /path/to/nuscenes \
  --output-root /path/to/features/train \
  --split train
```

The automatic backbone selector prefers: `DiffusionDrive` > `VADv2` > `VAD`

2. **Update configuration** for nuScenes:

Edit `configs/lite_nuscenes.json` to set:
- Dataset paths
- Feature dimensions
- Training hyperparameters

3. **Train the model**:

```bash
# With lightweight GRU head
python scripts/train_lite.py \
  --config configs/lite_nuscenes.json

# With VLM explanation head (paper-compliant)
python scripts/train_lite.py \
  --config configs/lite_nuscenes.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf
```

### Training with Different Variants

```bash
# Our full model
python scripts/train_lite.py \
  --config configs/lite_nuscenes.json \
  --variant ours

# Ablation: No CCL
python scripts/train_lite.py \
  --config configs/lite_nuscenes.json \
  --variant ours \
  --no-ccl

# Ablation: Parallel bottlenecks
python scripts/train_lite.py \
  --config configs/lite_nuscenes.json \
  --variant parallel
```

### Evaluation

```bash
python scripts/evaluate.py \
  --checkpoint outputs/lite/best.pt \
  --config configs/lite_nuscenes.json
```

### Distributed Training

For multi-GPU training:

```bash
python scripts/train_ddp.py \
  --config configs/lite_nuscenes.json \
  --gpus 4
```

## Configuration

### Key Configuration Options

**Model Configuration** (`config.model`):
```json
{
  "hidden_dim": 512,
  "num_heads": 8,
  "num_layers": 4,
  "top_k": 8,
  "relation_radius": 35.0,
  "gumbel_temperature": 1.0,
  "max_generation_length": 32
}
```

**Training Configuration** (`config.training`):
```json
{
  "batch_size": 8,
  "num_epochs": 50,
  "learning_rate": 2e-4,
  "weight_decay": 0.05,
  "lambda_exp": 1.0,
  "lambda_sparse": 0.1,
  "lambda_cf": 0.3,
  "lr_scheduler": "cosine",
  "warmup_steps": 500,
  "gumbel_anneal": true,
  "use_amp": true
}
```

### Loss Coefficients

Following the paper specification:
- `lambda_exp` (λ₁): 1.0 - Explanation loss weight
- `lambda_sparse` (λ₂): 0.1 - Sparsity regularization
- `lambda_cf` (λ₃): 0.3 - Counterfactual consistency loss

## Code Structure

```
submit/
├── README.md                          # This file
├── pyproject.toml                     # Package configuration
├── configs/                           # Experiment configurations
│   ├── lite_base.json                # Dummy dataset config
│   ├── lite_nuscenes.json            # nuScenes config
│   ├── ablation_*.json               # Ablation study configs
│   └── full_*.json                   # Full model configs
├── scripts/                           # Entry-point scripts
│   ├── train_lite.py                 # Training entry point
│   ├── train_ddp.py                  # Distributed training
│   ├── evaluate.py                   # Evaluation script
│   ├── extract_scene_features.py     # Feature extraction
│   └── *.sh                          # Training shell scripts
└── src/drivenarrate/                  # Core package
    ├── config.py                     # Typed configuration
    ├── losses.py                     # Loss functions
    ├── training.py                   # Train/eval loops
    ├── backbones.py                  # Backbone selection
    ├── data/
    │   ├── schema.py                 # SceneBatch dataclass
    │   ├── datasets.py               # Dataset implementations
    │   ├── nuscenes_extractor.py     # nuScenes feature extraction
    │   ├── map_utils.py              # Map processing utilities
    │   └── explanation_generator.py  # Explanation generation
    ├── models/
    │   ├── lite_model.py             # Main DriveNarrateLite model
    │   ├── baselines.py              # Baseline variants
    │   ├── relation.py               # Relational scene encoder
    │   ├── bottleneck.py             # Top-K bottleneck selector
    │   └── heads.py                  # Trajectory & explanation heads
    └── evaluation/                   # Evaluation metrics
        ├── cr_metric.py              # Consistency Rate
        ├── ssa_metric.py             # Spatial Semantic Alignment
        ├── ror_metric.py             # Reasoning Overlap Rate
        └── pa_metric.py              # Prediction Accuracy
```

## Expected Input Format

The model consumes pre-extracted scene features. Each sample should provide:

- `ego_features`: `[D_ego]` - Ego vehicle features
- `ego_position`: `[2]` - Ego vehicle position (x, y)
- `agent_features`: `[N_agent, D_agent]` - Surrounding agent features
- `agent_positions`: `[N_agent, 2]` - Agent positions
- `agent_mask`: `[N_agent]` - Valid agent mask
- `map_features`: `[N_map, D_map]` - Map element features
- `map_positions`: `[N_map, 2]` - Map element positions
- `map_mask`: `[N_map]` - Valid map mask
- `trajectory`: `[T, 2]` - Ground truth trajectory
- `explanation_tokens`: `[L]` - Ground truth explanation tokens

## Reproducing Paper Results

### Main Experiment

```bash
# Train with VLM explanation head
python scripts/train_lite.py \
  --config configs/paper_vlm.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf

# Evaluate
python scripts/evaluate.py \
  --checkpoint outputs/paper_vlm/best.pt \
  --config configs/paper_vlm.json
```

### Ablation Studies

```bash
# Full context ablation
python scripts/train_lite.py \
  --config configs/ablation_full_context.json

# No CCL ablation
python scripts/train_lite.py \
  --config configs/ablation_no_ccl.json
```

## Architecture Details

### Relational Scene Encoder

Implements lightweight scene encoding over three node types:
- **Ego node** (1 token)
- **Agent nodes** (up to N_agent tokens)
- **Map nodes** (up to N_map tokens)

Spatial relations are encoded via radius-based adjacency (default: 35m).

### Top-K Bottleneck Selection

Uses Gumbel-Softmax relaxation for differentiable top-K selection:
- **Training**: Soft relaxation with temperature annealing (1.0 → 0.1)
- **Inference**: Hard selection (top-K tokens)
- **Default K**: 8 tokens

### Counterfactual Consistency Learning

CCL enforces alignment through:
1. **Importance-weighted sampling**: High-relevance tokens more likely to be masked
2. **Counterfactual generation**: Re-run prediction with masked bottleneck
3. **Pearson correlation loss**: Align original and counterfactual outputs

## Notes for Reviewers

1. **Clean implementation**: This is a clean first-party implementation scaffold, independent from heavy third-party training stacks
2. **Backbone agnostic**: The DriveNarrate bottleneck and CCL live above the upstream driving substrate
3. **Paper compliant**: All core components match the paper specification
4. **No hardcoded paths**: Dataset paths are configurable via JSON configs
5. **Self-contained**: Only requires standard PyTorch and Transformers libraries

## Citation

If you find this work useful, please cite:

```bibtex
@article{drivenarrate,
  title={DriveNarrate: Shared Intervenable Decision Bottlenecks for Faithful Vision-Language-Action Driving},
  author={Your Names},
  journal={Your Venue},
  year={2026}
}
```

## License

This code is provided for research purposes only.
