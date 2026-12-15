import csv
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_sample_efficiency import (
    ALGORITHMS,
    analyze_sample_efficiency,
    first_sustained_crossing,
)
from src.utils import resolve_stored_path, to_portable_path


class SampleEfficiencyAnalysisTests(unittest.TestCase):
    def test_requires_two_consecutive_qualifying_blocks(self) -> None:
        bins = [
            (5000, 16.0),
            (10000, 14.0),
            (15000, 15.0),
            (20000, 17.0),
            (25000, 20.0),
        ]

        self.assertEqual(first_sustained_crossing(bins, 15.0, 2), 20000)

    def test_returns_none_when_threshold_is_not_sustained(self) -> None:
        bins = [(5000, 16.0), (10000, 14.0), (15000, 15.0)]

        self.assertIsNone(first_sustained_crossing(bins, 15.0, 2))

    def test_resolves_relative_and_relocated_windows_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            target = root / "runs" / "dqn"
            target.mkdir(parents=True)

            self.assertEqual(resolve_stored_path("runs/dqn", root), target)
            self.assertEqual(
                resolve_stored_path(
                    r"C:\other_machine\DOOM\results\comp\runs\dqn",
                    root,
                ),
                target,
            )
            self.assertEqual(to_portable_path(target, root), "runs/dqn")

    def test_analyze_sample_efficiency_reads_relative_run_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            runs = []
            for algorithm in ALGORITHMS:
                for seed in range(3):
                    run_id = f"{algorithm}_test_seed{seed}"
                    if algorithm in ("dqn", "dueling"):
                        run_dir = results_dir / "runs" / algorithm
                        run_dir.mkdir(parents=True, exist_ok=True)
                        with (run_dir / f"{run_id}.csv").open(
                            "w", newline="", encoding="utf-8"
                        ) as metrics_file:
                            writer = csv.DictWriter(
                                metrics_file,
                                fieldnames=("episode", "step", "episode_return"),
                            )
                            writer.writeheader()
                            writer.writerows(
                                [
                                    {"episode": 1, "step": 2500, "episode_return": 16.0},
                                    {"episode": 2, "step": 7500, "episode_return": 18.0},
                                ]
                            )
                    else:
                        run_dir = results_dir / "runs" / algorithm / run_id
                        run_dir.mkdir(parents=True, exist_ok=True)
                        with (run_dir / "training_metrics.csv").open(
                            "w", newline="", encoding="utf-8"
                        ) as metrics_file:
                            writer = csv.DictWriter(
                                metrics_file,
                                fieldnames=("sampled_steps", "episode_return_mean"),
                            )
                            writer.writeheader()
                            writer.writerows(
                                [
                                    {"sampled_steps": 2500, "episode_return_mean": 16.0},
                                    {"sampled_steps": 7500, "episode_return_mean": 18.0},
                                ]
                            )
                    runs.append(
                        {
                            "algorithm": algorithm,
                            "seed": seed,
                            "steps": 10000,
                            "run_id": run_id,
                            "run_dir": to_portable_path(run_dir, results_dir),
                        }
                    )

            with (results_dir / "comparison_runs.csv").open(
                "w", newline="", encoding="utf-8"
            ) as runs_file:
                writer = csv.DictWriter(
                    runs_file,
                    fieldnames=("algorithm", "seed", "steps", "run_id", "run_dir"),
                )
                writer.writeheader()
                writer.writerows(runs)

            output_path, summaries = analyze_sample_efficiency(
                results_dir,
                threshold=15.0,
                bin_size=5000,
                consecutive_bins=2,
            )
            self.assertTrue(output_path.is_file())
            self.assertTrue(all(row["reached"] for row in summaries))


if __name__ == "__main__":
    unittest.main()
