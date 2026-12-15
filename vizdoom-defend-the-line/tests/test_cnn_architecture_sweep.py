import tempfile
import unittest
from pathlib import Path

import torch

from scripts.sweep_cnn_architectures import (
    _write_heatmap,
    expand_architectures,
    load_sweep_config,
)
from src.networks import DQNNetwork, DuelingDQNNetwork


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CnnArchitectureSweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_sweep_config(
            PROJECT_ROOT / "configs" / "cnn_architecture_sweep.yaml"
        )
        self.candidates = expand_architectures(self.config)

    def test_sweep_uses_nine_balanced_architectures_and_includes_baseline(self) -> None:
        self.assertEqual(len(self.candidates), 9)
        factor_names = ("depth", "channel_multiplier", "geometry", "head_size")
        for left_index, left_name in enumerate(factor_names):
            for right_name in factor_names[left_index + 1 :]:
                observed = {
                    (candidate[left_name], candidate[right_name])
                    for candidate in self.candidates
                }
                self.assertEqual(len(observed), 9)

        self.assertTrue(
            any(
                candidate["depth"] == 3
                and candidate["channel_multiplier"] == 1.0
                and candidate["geometry"] == "current"
                and candidate["head_size"] == 512
                and candidate["conv_filters"]
                == [[32, 8, 4], [64, 4, 2], [64, 3, 1]]
                for candidate in self.candidates
            )
        )

    def test_networks_support_swept_depths_and_preserve_q_output_shape(self) -> None:
        for candidate in (
            self.candidates[0],
            self.candidates[3],
            self.candidates[6],
        ):
            network = DQNNetwork(
                input_channels=4,
                n_actions=3,
                input_shape=(4, 84, 84),
                conv_filters=candidate["conv_filters"],
                head_size=candidate["head_size"],
            )
            output = network(torch.zeros((2, 4, 84, 84), dtype=torch.uint8))
            self.assertEqual(output.shape, (2, 3))

        dueling = DuelingDQNNetwork(
            input_channels=4,
            n_actions=3,
            input_shape=(4, 84, 84),
            conv_filters=self.candidates[0]["conv_filters"],
            head_size=self.candidates[0]["head_size"],
        )
        self.assertEqual(
            dueling(torch.zeros((2, 4, 84, 84), dtype=torch.uint8)).shape,
            (2, 3),
        )

    def test_heatmap_is_written_for_one_algorithm(self) -> None:
        summaries = [
            {
                "algorithm": "dqn",
                **candidate,
                "mean_eval_return": float(index),
                "std_eval_return_across_seeds": 0.5,
            }
            for index, candidate in enumerate(self.candidates)
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "heatmap_dqn.html"
            _write_heatmap("dqn", summaries, output_path)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
