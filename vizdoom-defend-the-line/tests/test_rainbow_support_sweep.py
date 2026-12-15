import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.sweep_rainbow_support import (
    load_sweep_config,
    run_sweep,
)


class RainbowSupportSweepTests(unittest.TestCase):
    def test_project_config_has_three_supports_and_nine_runs(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        config = load_sweep_config(
            project_root / "configs" / "rainbow_support_sweep.yaml"
        )

        self.assertEqual(config["steps"], 10_000)
        self.assertEqual(config["seeds"], [0, 1, 2])
        self.assertEqual(len(config["support_ranges"]), 3)
        self.assertEqual(len(config["support_ranges"]) * len(config["seeds"]), 9)

    def test_sweep_applies_each_support_and_writes_reports(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        config = load_sweep_config(
            project_root / "configs" / "rainbow_support_sweep.yaml"
        )
        config["steps"] = 10
        config["seeds"] = [0]
        calls = []

        def fake_train(
            algorithm,
            training_config,
            steps,
            seed,
            output_root,
            *,
            save_checkpoint,
        ):
            calls.append(
                (
                    algorithm,
                    training_config["training"]["v_min"],
                    training_config["training"]["v_max"],
                )
            )
            self.assertFalse(save_checkpoint)
            run_dir = output_root / f"rainbow_test_seed{seed}"
            run_dir.mkdir()
            (run_dir / "training_metrics.csv").write_text(
                "episode_return_mean\n1.0\n3.0\n",
                encoding="utf-8",
            )
            (run_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "sampled_steps": steps,
                        "duration_seconds": 1.0,
                        "run_id": run_dir.name,
                    }
                ),
                encoding="utf-8",
            )
            return run_dir

        with tempfile.TemporaryDirectory() as temporary_directory:
            sweep_dir = Path(temporary_directory) / "support_sweep"
            with mock.patch(
                "scripts.sweep_rainbow_support.train",
                side_effect=fake_train,
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_sweep(config, sweep_dir)

            with (sweep_dir / "support_sweep_runs.csv").open(
                newline="",
                encoding="utf-8",
            ) as runs_file:
                self.assertEqual(len(list(csv.DictReader(runs_file))), 3)
            self.assertTrue((sweep_dir / "support_sweep_summary.csv").is_file())
            self.assertTrue(
                (sweep_dir / "support_sweep_comparison.html").is_file()
            )

        self.assertEqual(len(calls), 3)
        self.assertEqual(
            {(v_min, v_max) for _, v_min, v_max in calls},
            {(-100.0, 100.0), (-50.0, 50.0), (-25.0, 50.0)},
        )


if __name__ == "__main__":
    unittest.main()
