import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from scripts.sweep import expand_grid, load_config, run_sweep, validate_config


def _write_fake_metrics(args, episode_returns):
    metrics_path = (
        Path(args.log_dir)
        / f"fake_{args.algorithm}_{args.learning_rate:g}_{args.gamma:g}_{args.seed}.csv"
    )
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=["episode", "step", "episode_return"],
        )
        writer.writeheader()
        for episode, episode_return in enumerate(episode_returns, start=1):
            writer.writerow(
                {
                    "episode": episode,
                    "step": episode * 100,
                    "episode_return": episode_return,
                }
            )
    return str(metrics_path)


class SweepConfigTests(unittest.TestCase):
    def test_project_sweep_config_expands_to_25_combinations_and_150_runs(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        config = load_config(project_root / "configs" / "sweep.yaml")

        combinations = expand_grid(config["grid"])
        total_runs = (
            len(config["algorithms"]) * len(combinations) * len(config["seeds"])
        )

        self.assertEqual(len(combinations), 25)
        self.assertEqual(total_runs, 150)
        self.assertEqual(config["steps"], 10_000)
        self.assertEqual(config["seeds"], [0, 1, 2])

    def test_grid_requires_five_values_for_each_parameter(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 5 unique numbers"):
            validate_config(
                {
                    "algorithms": ["dqn"],
                    "steps": 10_000,
                    "seeds": [0, 1, 2],
                    "grid": {
                        "learning_rate": [1e-4, 5e-4],
                        "gamma": [0.9, 0.95, 0.99, 0.995, 0.999],
                    },
                },
            )

    def test_sweep_aggregates_seed_results_and_writes_heatmap(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        config_path = project_root / "configs" / "sweep.yaml"
        config = load_config(config_path)
        config["algorithms"] = ["dqn"]

        def fake_train(args, *, save_checkpoint, generate_report):
            self.assertFalse(save_checkpoint)
            self.assertFalse(generate_report)
            metrics_path = _write_fake_metrics(
                args,
                [
                    float(args.seed),
                    float(args.seed + 1),
                    float(args.seed + 2),
                ],
            )
            return {
                "run_id": f"dqn_seed{args.seed}",
                "csv_path": metrics_path,
                "metadata_path": "metadata.json",
                "episodes_completed": 3,
                "episode_returns": [
                    float(args.seed),
                    float(args.seed + 1),
                    float(args.seed + 2),
                ],
                "duration_seconds": 1.0,
            }

        with tempfile.TemporaryDirectory() as output_directory:
            with mock.patch("scripts.sweep.train", side_effect=fake_train) as train_mock:
                with contextlib.redirect_stdout(io.StringIO()):
                    sweep_dir = run_sweep(
                        config,
                        Path(output_directory),
                    )

            self.assertEqual(train_mock.call_count, 75)
            with (sweep_dir / "sweep_runs.csv").open(
                newline="", encoding="utf-8"
            ) as runs_file:
                run_rows = list(csv.DictReader(runs_file))
            with (sweep_dir / "sweep_summary.csv").open(
                newline="", encoding="utf-8"
            ) as summary_file:
                summary_rows = list(csv.DictReader(summary_file))

            self.assertEqual(len(run_rows), 75)
            self.assertEqual(len(summary_rows), 25)
            self.assertEqual(
                float(summary_rows[0]["mean_return_last_episodes"]),
                2.0,
            )
            self.assertTrue((sweep_dir / "sweep_heatmap.html").is_file())
            self.assertTrue((sweep_dir / "sweep_comparison.html").is_file())

            with mock.patch(
                "scripts.sweep.train",
                side_effect=AssertionError("report-only must not train"),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    from scripts.sweep import regenerate_sweep_reports

                    regenerate_sweep_reports(sweep_dir)

    def test_resume_skips_completed_runs_and_keeps_existing_results(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        config = load_config(project_root / "configs" / "sweep.yaml")
        config["algorithms"] = ["dqn"]

        def fake_train(args, *, save_checkpoint, generate_report):
            self.assertFalse(save_checkpoint)
            self.assertFalse(generate_report)
            metrics_path = _write_fake_metrics(
                args,
                [float(args.seed)],
            )
            return {
                "run_id": f"dqn_seed{args.seed}",
                "csv_path": metrics_path,
                "metadata_path": "metadata.json",
                "episodes_completed": 1,
                "episode_returns": [float(args.seed)],
                "duration_seconds": 1.0,
            }

        with tempfile.TemporaryDirectory() as output_directory:
            sweep_dir = Path(output_directory) / "existing_sweep"
            runs_dir = sweep_dir / "runs"
            runs_dir.mkdir(parents=True)
            config_path = sweep_dir / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            run_fields = [
                "algorithm",
                "learning_rate",
                "gamma",
                "seed",
                "steps",
                "episodes_completed",
                "mean_return_last_episodes",
                "duration_seconds",
                "run_id",
                "metrics_csv",
                "metadata_json",
            ]
            with (sweep_dir / "sweep_runs.csv").open(
                "w", newline="", encoding="utf-8"
            ) as runs_file:
                writer = csv.DictWriter(runs_file, fieldnames=run_fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "algorithm": "dqn",
                        "learning_rate": 0.00001,
                        "gamma": 0.90,
                        "seed": 0,
                        "steps": 10_000,
                        "episodes_completed": 1,
                        "mean_return_last_episodes": 1.0,
                        "duration_seconds": 1.0,
                        "run_id": "already-complete",
                        "metrics_csv": str(runs_dir / "already-complete.csv"),
                        "metadata_json": "already-complete.json",
                    }
                )
            (runs_dir / "already-complete.csv").write_text(
                "episode,step,episode_return\n1,100,1.0\n",
                encoding="utf-8",
            )

            with mock.patch("scripts.sweep.train", side_effect=fake_train) as train_mock:
                with contextlib.redirect_stdout(io.StringIO()):
                    resumed_dir = run_sweep(
                        config,
                        resume_dir=sweep_dir,
                    )

            self.assertEqual(resumed_dir, sweep_dir)
            self.assertEqual(train_mock.call_count, 74)
            with (sweep_dir / "sweep_runs.csv").open(
                newline="", encoding="utf-8"
            ) as runs_file:
                run_rows = list(csv.DictReader(runs_file))
            self.assertEqual(len(run_rows), 75)
            self.assertEqual(run_rows[0]["run_id"], "already-complete")
            self.assertTrue((sweep_dir / "sweep_summary.csv").is_file())
            self.assertTrue((sweep_dir / "sweep_heatmap.html").is_file())
            self.assertTrue((sweep_dir / "sweep_comparison.html").is_file())


if __name__ == "__main__":
    unittest.main()
