import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from scripts.sweep_rllib import (
    _expected_keys,
    _selection_score,
    expand_grid,
    load_sweep_config,
    run_sweep,
)


class RLLibSweepTests(unittest.TestCase):
    def test_project_sweep_has_25_combinations_per_algorithm(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        config = load_sweep_config(project_root / "configs" / "sweep_rllib.yaml")

        self.assertEqual(config["steps"], 10_000)
        self.assertEqual(config["seeds"], [0, 1, 2])
        self.assertEqual(len(expand_grid(config["algorithms"]["ppo"]["grid"])), 25)
        self.assertEqual(len(expand_grid(config["algorithms"]["rainbow"]["grid"])), 25)
        self.assertEqual(len(_expected_keys(config)), 150)
        self.assertEqual(len(_expected_keys(config)) * config["steps"], 1_500_000)

    def test_selection_score_averages_last_nonempty_iteration_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics_path = Path(temp_dir) / "training_metrics.csv"
            with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
                writer = csv.DictWriter(
                    metrics_file,
                    fieldnames=["episode_return_mean"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"episode_return_mean": "1"},
                        {"episode_return_mean": ""},
                        {"episode_return_mean": "3"},
                        {"episode_return_mean": "5"},
                    ]
                )

            score, iterations = _selection_score(metrics_path, 2)

        self.assertEqual(score, 4)
        self.assertEqual(iterations, 2)

    def test_selection_score_fails_when_rllib_reported_no_episode_returns(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics_path = Path(temp_dir) / "training_metrics.csv"
            metrics_path.write_text(
                "episode_return_mean\n\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "did not report"):
                _selection_score(metrics_path, 10)

    def test_sweep_saves_candidate_runs_and_resume_skips_them(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            source_config = project_root / "configs" / "sweep_rllib.yaml"
            raw_config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
            raw_config["steps"] = 10
            raw_config["seeds"] = [0]
            config_path = temp_root / "sweep.yaml"
            config_path.write_text(
                yaml.safe_dump(raw_config, sort_keys=False),
                encoding="utf-8",
            )
            config = load_sweep_config(config_path, project_root / "configs")
            sweep_dir = temp_root / "test_sweep"
            call_count = 0

            def fake_train(
                algorithm,
                training_config,
                steps,
                seed,
                output_root,
                *,
                save_checkpoint,
            ):
                nonlocal call_count
                self.assertFalse(save_checkpoint)
                call_count += 1
                params = training_config["training"]
                run_dir = output_root / (
                    f"{algorithm}_{params['learning_rate']:g}_"
                    f"{params['gamma']:g}_{seed}"
                )
                run_dir.mkdir()
                with (run_dir / "training_metrics.csv").open(
                    "w",
                    newline="",
                    encoding="utf-8",
                ) as metrics_file:
                    writer = csv.DictWriter(
                        metrics_file,
                        fieldnames=["episode_return_mean"],
                    )
                    writer.writeheader()
                    writer.writerows(
                        [
                            {"episode_return_mean": 1.0},
                            {"episode_return_mean": 3.0},
                            {"episode_return_mean": 5.0},
                        ]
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

            with mock.patch(
                "scripts.sweep_rllib.train",
                side_effect=fake_train,
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    run_sweep(config, sweep_dir)
                self.assertEqual(call_count, 50)

                saved_config = load_sweep_config(
                    sweep_dir / "sweep_config.yaml",
                    sweep_dir / "base_configs",
                )
                call_count = 0
                with contextlib.redirect_stdout(io.StringIO()):
                    run_sweep(saved_config, sweep_dir, resume=True)

            self.assertEqual(call_count, 0)
            with (sweep_dir / "sweep_runs.csv").open(
                newline="",
                encoding="utf-8",
            ) as runs_file:
                self.assertEqual(len(list(csv.DictReader(runs_file))), 50)
            self.assertTrue((sweep_dir / "sweep_summary.csv").is_file())
            self.assertTrue((sweep_dir / "sweep_heatmap.html").is_file())


if __name__ == "__main__":
    unittest.main()
