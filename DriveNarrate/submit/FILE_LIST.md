# DriveNarrate ACM Supplementary Material - File List

This document provides a complete inventory of files in the supplementary material package for **DriveNarrate: Shared Intervenable Decision Bottlenecks for Faithful Vision-Language-Action Driving**.

## Package Structure

```
submit/
├── README.md                          # Main documentation (325 lines)
├── FILE_LIST.md                       # This file
├── SUPPLEMENTARY_GUIDE.md             # Reviewer guide (358 lines)
├── SUBMISSION_SUMMARY.md              # Preparation summary
├── requirements.txt                   # Python dependencies
├── pyproject.toml                     # Python package configuration
├── .gitignore                         # Git ignore rules
├── configs/                           # Experiment configurations (15 files)
├── scripts/                           # Entry-point scripts (9 files)
└── src/drivenarrate/                  # Core package (8 modules)
    ├── __init__.py
    ├── config.py
    ├── losses.py
    ├── training.py
    ├── backbones.py
    ├── data/                          # Data module (6 files)
    ├── models/                        # Models module (6 files)
    └── evaluation/                    # Evaluation module (6 files)
```

## Detailed File Inventory

### 1. Documentation (4 files)

| File | Lines | Description |
|------|-------|-------------|
| `README.md` | 325 | Complete documentation with installation, usage, configuration, and architecture details |
| `FILE_LIST.md` | 228 | This file list |
| `SUPPLEMENTARY_GUIDE.md` | 358 | Reviewer-oriented quick start guide |
| `SUBMISSION_SUMMARY.md` | 312 | Preparation summary and checklist |

### 2. Package Configuration (3 files)

| File | Lines | Description |
|------|-------|-------------|
| `requirements.txt` | 31 | Python dependencies (core + optional) |
| `pyproject.toml` | 20 | Python package build configuration (setuptools) |
| `.gitignore` | 43 | Git ignore rules for outputs, cache, and IDE files |

### 3. Configuration Files (15 files)

**Base Configurations:**
| File | Lines | Description |
|------|-------|-------------|
| `configs/lite_base.json` | 50 | Dummy dataset configuration for testing |
| `configs/lite_nuscenes.json` | 50 | nuScenes dataset configuration |
| `configs/lite_nuscenes_mini.json` | ~40 | Mini nuScenes configuration for quick tests |

**Main Experiment Configurations:**
| File | Lines | Description |
|------|-------|-------------|
| `configs/nuscenes_main.json` | 50 | Main nuScenes experiment |
| `configs/paper_main.json` | 50 | Paper main experiment configuration |
| `configs/paper_main_fixed.json` | 50 | Fixed paper main configuration |
| `configs/paper_vlm.json` | 50 | Paper VLM experiment (7B model) |

**Ablation Study Configurations:**
| File | Lines | Description |
|------|-------|-------------|
| `configs/ablation_full_context.json` | 50 | Full context ablation (no bottleneck) |
| `configs/ablation_no_ccl.json` | 50 | No CCL ablation |
| `configs/full_full_context.json` | 50 | Full context variant |
| `configs/full_ours.json` | 50 | Full model (ours) |
| `configs/full_ours_no_ccl.json` | 50 | Full model without CCL |
| `configs/full_parallel.json` | 50 | Parallel bottlenecks variant |
| `configs/full_shared_latent.json` | 50 | Shared latent variant |
| `configs/full_static_slot.json` | 50 | Static slot variant |

### 4. Scripts (9 files)

**Training Scripts:**
| File | Lines | Description |
|------|-------|-------------|
| `scripts/train_lite.py` | 130 | Main training entry point with CLI args |
| `scripts/train_ddp.py` | ~160 | Distributed data parallel training |

**Evaluation & Analysis Scripts:**
| File | Lines | Description |
|------|-------|-------------|
| `scripts/evaluate.py` | ~200 | Model evaluation script |
| `scripts/build_cache.py` | ~90 | Build data cache from raw datasets |
| `scripts/extract_scene_features.py` | ~100 | Extract features from backbone models |

**Experiment Scripts:**
| File | Lines | Description |
|------|-------|-------------|
| `scripts/test_vlm.py` | ~80 | VLM head testing script |
| `scripts/generate_figures.py` | ~250 | Generate paper figures |
| `scripts/run_intervention.py` | ~110 | Run intervention experiments |
| `scripts/run_dropout_analysis.py` | ~90 | Run subgraph dropout analysis |

### 5. Core Package - Root Module (5 files)

| File | Lines | Description |
|------|-------|-------------|
| `src/drivenarrate/__init__.py` | 14 | Package initialization and exports |
| `src/drivenarrate/config.py` | ~80 | Typed configuration classes (dataclass) |
| `src/drivenarrate/losses.py` | ~110 | Loss functions (trajectory, explanation, CCL) |
| `src/drivenarrate/training.py` | ~200 | Training/evaluation loops, optimizer, scheduler |
| `src/drivenarrate/backbones.py` | ~80 | Backbone model selection utilities |

### 6. Core Package - Data Module (6 files)

| File | Lines | Description |
|------|-------|-------------|
| `src/drivenarrate/data/__init__.py` | ~10 | Data module initialization |
| `src/drivenarrate/data/schema.py` | ~30 | SceneBatch dataclass definition |
| `src/drivenarrate/data/datasets.py` | ~240 | Dataset implementations (dummy, nuscenes) |
| `src/drivenarrate/data/nuscenes_extractor.py` | ~420 | nuScenes feature extraction pipeline |
| `src/drivenarrate/data/map_utils.py` | ~230 | Map processing utilities |
| `src/drivenarrate/data/explanation_generator.py` | ~240 | Explanation text generation utilities |

### 7. Core Package - Models Module (6 files)

| File | Lines | Description |
|------|-------|-------------|
| `src/drivenarrate/models/__init__.py` | ~10 | Models module initialization |
| `src/drivenarrate/models/lite_model.py` | ~280 | Main DriveNarrateLite model class |
| `src/drivenarrate/models/baselines.py` | ~380 | Baseline variant implementations |
| `src/drivenarrate/models/relation.py` | ~150 | Relational scene encoder |
| `src/drivenarrate/models/bottleneck.py` | ~80 | Top-K bottleneck selector (Gumbel-Softmax) |
| `src/drivenarrate/models/heads.py` | ~390 | Trajectory and explanation heads (GRU, VLM) |

### 8. Core Package - Evaluation Module (6 files)

| File | Lines | Description |
|------|-------|-------------|
| `src/drivenarrate/evaluation/__init__.py` | ~5 | Evaluation module initialization |
| `src/drivenarrate/evaluation/metrics.py` | ~320 | Core metrics (ADE, FDE, CR, SSA, ROR, PA) |
| `src/drivenarrate/evaluation/text_metrics.py` | ~170 | Text evaluation metrics (BLEU, ROUGE, etc.) |
| `src/drivenarrate/evaluation/intervention.py` | ~200 | Intervention analysis utilities |
| `src/drivenarrate/evaluation/subgraph_dropout.py` | ~250 | Subgraph dropout analysis |
| `src/drivenarrate/evaluation/paraphrase.py` | ~170 | Paraphrase generation and evaluation |

## Code Statistics

### Total Files
- **Python files**: 33
- **Configuration files**: 15 (JSON)
- **Documentation files**: 4 (Markdown)
- **Package config**: 3 (requirements.txt, TOML, gitignore)
- **Total**: 55 files

### Code Volume
- **Total Python code**: ~3,500 lines
- **Configuration**: ~750 lines (JSON)
- **Documentation**: ~1,200 lines (Markdown)
- **Dependencies**: 31 lines (requirements.txt)

### Module Breakdown
- **Models**: ~1,300 lines (37%)
- **Data**: ~1,200 lines (34%)
- **Evaluation**: ~1,100 lines (31%)
- **Training & Config**: ~400 lines
- **Scripts**: ~1,200 lines

## Key Features

### ✅ Anonymized for Review
- No author names or affiliations
- No institutional identifiers
- Generic citation placeholder
- Clean first-party implementation

### ✅ No Hardcoded Paths
- All paths configurable via JSON configs
- Dataset paths use relative or placeholder paths
- Output directories configurable

### ✅ Self-Contained
- Only requires PyTorch >= 2.2
- Optional: transformers library for VLM head
- No heavy third-party training frameworks

### ✅ Paper Compliant
- All core components match paper specification
- Counterfactual Consistency Learning (CCL) implemented
- Top-K bottleneck with Gumbel-Softmax
- Shared bottleneck architecture
- Multiple ablation variants included

### ✅ Reproducible
- Seeded random operations
- Deterministic training loops
- Configuration saved with checkpoints
- Dummy dataset for quick testing

## Usage Quick Reference

### Installation
```bash
pip install -e .
```

### Quick Test
```bash
python scripts/train_lite.py --config configs/lite_base.json
```

### Training on nuScenes
```bash
python scripts/train_lite.py --config configs/lite_nuscenes.json
```

### With VLM Head
```bash
python scripts/train_lite.py --config configs/lite_nuscenes.json \
  --use-vlm --llm-model llava-hf/llava-1.5-7b-hf
```

### Distributed Training
```bash
python scripts/train_ddp.py --config configs/lite_nuscenes.json --gpus 4
```

## Notes for Reviewers

1. **Clean Implementation**: This is a clean first-party implementation, independent from heavy third-party training stacks
2. **Backbone Agnostic**: The DriveNarrate bottleneck and CCL live above the upstream driving substrate
3. **All Variants Included**: Code supports all ablation variants mentioned in the paper
4. **Self-Contained**: Only requires standard PyTorch and optionally Transformers
5. **Reproducible**: Dummy dataset allows testing without external data dependencies

## Contact

For questions about the supplementary material, please contact through the conference submission system.
