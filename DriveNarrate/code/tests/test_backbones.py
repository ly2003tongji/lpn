from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.backbones import detect_available_backbones, resolve_backbone


class BackboneDetectionTest(unittest.TestCase):
    def test_prefers_vadv2_when_vad_repo_contains_vadv2(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "VAD"
            (root / "tools").mkdir(parents=True)
            (root / "VADv2").mkdir(parents=True)
            (root / "README.md").write_text("VAD repo")
            (root / "tools" / "train.py").write_text("pass")
            (root / "tools" / "test.py").write_text("pass")
            (root / "VADv2" / "VADv2_head.py").write_text("pass")
            (root / "VADv2" / "VADv2_config_voca4096.py").write_text("pass")

            detected = [spec.name for spec in detect_available_backbones(root)]
            self.assertEqual(detected[0], "vadv2")
            self.assertEqual(resolve_backbone("auto", root).name, "vadv2")


if __name__ == "__main__":
    unittest.main()
