from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from drivenarrate.backbones import detect_available_backbones, resolve_backbone


class BackboneSelectionTest(unittest.TestCase):
    def test_auto_prefers_vadv2_over_vad(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "README.md").write_text("mock")
            (root / "tools").mkdir()
            (root / "tools" / "train.py").write_text("pass")
            (root / "tools" / "test.py").write_text("pass")
            (root / "VADv2").mkdir()
            (root / "VADv2" / "VADv2_head.py").write_text("pass")
            (root / "VADv2" / "VADv2_config_voca4096.py").write_text("pass")

            detected = [spec.name for spec in detect_available_backbones(root)]
            self.assertEqual(detected[0], "vadv2")
            self.assertEqual(resolve_backbone("auto", root).name, "vadv2")


if __name__ == "__main__":
    unittest.main()
