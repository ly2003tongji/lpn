from __future__ import annotations

import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.config import ExperimentConfig
from drivenarrate.data.datasets import DummySceneDataset, collate_scene_batches
from drivenarrate.models.lite_model import DriveNarrateLite


class DriveNarrateLiteShapeTest(unittest.TestCase):
    def test_forward_shapes(self):
        config = ExperimentConfig()
        dataset = DummySceneDataset(num_samples=2, config=config, seed=0)
        batch = collate_scene_batches([dataset[0], dataset[1]], pad_token_id=config.dataset.pad_token_id)
        model = DriveNarrateLite(config.dataset, config.model)
        outputs = model(batch, run_counterfactual=True)

        self.assertEqual(outputs.trajectory.shape, (2, config.dataset.trajectory_horizon, 2))
        self.assertEqual(outputs.explanation_logits.shape[0], 2)
        self.assertEqual(outputs.bottleneck.selected_tokens.shape[0], 2)
        self.assertIsNotNone(outputs.counterfactual_trajectory)
        self.assertIsNotNone(outputs.counterfactual_explanation_state)


if __name__ == "__main__":
    unittest.main()
