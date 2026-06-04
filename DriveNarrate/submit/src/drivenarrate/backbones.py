from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    priority: int
    description: str


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "diffusiondrive": BackboneSpec(
        name="diffusiondrive",
        priority=3,
        description="Latest preferred real-time diffusion-based driving substrate.",
    ),
    "vadv2": BackboneSpec(
        name="vadv2",
        priority=2,
        description="Strong vectorized probabilistic planner and good integration compromise.",
    ),
    "vad": BackboneSpec(
        name="vad",
        priority=1,
        description="Compatibility fallback for older vectorized-driving setups.",
    ),
}


def _looks_like_diffusiondrive(root: Path) -> bool:
    return "diffusiondrive" in root.name.lower() or (root / "navsim").exists()


def _looks_like_vadv2(root: Path) -> bool:
    return (root / "VADv2" / "VADv2_head.py").exists() and (
        root / "VADv2" / "VADv2_config_voca4096.py"
    ).exists()


def _looks_like_vad(root: Path) -> bool:
    return (root / "README.md").exists() and (
        (root / "tools" / "train.py").exists() or (root / "tools" / "test.py").exists()
    )


def detect_available_backbones(root: str | Path) -> list[BackboneSpec]:
    root = Path(root)
    detected: list[BackboneSpec] = []
    if _looks_like_diffusiondrive(root):
        detected.append(BACKBONE_SPECS["diffusiondrive"])
    if _looks_like_vadv2(root):
        detected.append(BACKBONE_SPECS["vadv2"])
    if _looks_like_vad(root):
        detected.append(BACKBONE_SPECS["vad"])
    return sorted(detected, key=lambda spec: spec.priority, reverse=True)


def resolve_backbone(backbone: str, root: str | Path) -> BackboneSpec:
    root = Path(root)
    if backbone == "auto":
        candidates = detect_available_backbones(root)
        if not candidates:
            raise FileNotFoundError(
                f"Could not auto-detect a supported backbone under {root}. "
                "Expected a DiffusionDrive, VADv2, or VAD-style checkout."
            )
        return candidates[0]

    if backbone not in BACKBONE_SPECS:
        raise ValueError(f"Unsupported backbone: {backbone}")

    spec = BACKBONE_SPECS[backbone]
    available = {candidate.name for candidate in detect_available_backbones(root)}
    if backbone not in available:
        raise FileNotFoundError(
            f"Backbone root {root} does not look like {backbone}. "
            f"Detected candidates: {sorted(available) if available else 'none'}"
        )
    return spec


def recommended_priority() -> list[str]:
    return [spec.name for spec in sorted(BACKBONE_SPECS.values(), key=lambda spec: spec.priority, reverse=True)]
