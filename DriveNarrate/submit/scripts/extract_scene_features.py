from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.backbones import detect_available_backbones, recommended_priority, resolve_backbone

@dataclass
class ExtractionConfig:
    backbone: str
    nuscenes_root: Path
    backbone_root: Path
    output_root: Path
    split: str
    limit: int | None


def parse_args() -> ExtractionConfig:
    parser = argparse.ArgumentParser(description="Prepare DriveNarrate Lite scene caches from an upstream driving backbone.")
    parser.add_argument("--backbone", choices=["auto", "diffusiondrive", "vadv2", "vad"], default="auto")
    parser.add_argument("--nuscenes-root", required=True)
    parser.add_argument("--backbone-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--split", default="train", choices=["train", "val", "mini"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    return ExtractionConfig(
        backbone=args.backbone,
        nuscenes_root=Path(args.nuscenes_root),
        backbone_root=Path(args.backbone_root),
        output_root=Path(args.output_root),
        split=args.split,
        limit=args.limit,
    )


def validate_inputs(cfg: ExtractionConfig) -> None:
    if not cfg.nuscenes_root.exists():
        raise FileNotFoundError(f"nuScenes root not found: {cfg.nuscenes_root}")
    if not cfg.backbone_root.exists():
        raise FileNotFoundError(f"Backbone root not found: {cfg.backbone_root}")
    cfg.output_root.mkdir(parents=True, exist_ok=True)


def write_manifest(cfg: ExtractionConfig, resolved_backbone: str, detected_backbones: list[str]) -> None:
    manifest = {
        "requested_backbone": cfg.backbone,
        "resolved_backbone": resolved_backbone,
        "detected_backbones": detected_backbones,
        "recommended_priority": recommended_priority(),
        "nuscenes_root": str(cfg.nuscenes_root),
        "backbone_root": str(cfg.backbone_root),
        "split": cfg.split,
        "limit": cfg.limit,
        "status": "scaffold_only",
        "next_step": "Implement backbone-specific feature extraction for ego / agent / map tokens.",
    }
    (cfg.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    cfg = parse_args()
    validate_inputs(cfg)
    detected = [spec.name for spec in detect_available_backbones(cfg.backbone_root)]
    resolved = resolve_backbone(cfg.backbone, cfg.backbone_root)
    write_manifest(cfg, resolved_backbone=resolved.name, detected_backbones=detected)
    print(f"[DriveNarrate] Requested backbone: {cfg.backbone}")
    print(f"[DriveNarrate] Resolved backbone: {resolved.name}")
    print(f"[DriveNarrate] Recommended priority: {', '.join(recommended_priority())}")
    if detected:
        print(f"[DriveNarrate] Detected at root: {', '.join(detected)}")
    print(f"[DriveNarrate] Output root: {cfg.output_root}")
    print("[DriveNarrate] This scaffold intentionally stays backbone-agnostic.")
    print("[DriveNarrate] Next implementation target: export ego / agent / map token caches into .pt samples.")


if __name__ == "__main__":
    main()
