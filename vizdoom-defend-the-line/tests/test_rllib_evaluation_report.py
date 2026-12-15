import json
import tempfile
import unittest
from pathlib import Path

from scripts.plot_rllib_evaluation_results import (
    _load_runs,
    build_evaluation_report,
)


def _write_run(
    results_dir: Path,
    algorithm: str,
    training_seed: int,
    evaluation_seed: int,
) -> None:
    run_id = f"{algorithm}_test_seed{training_seed}"
    run_dir = results_dir / run_id
    run_dir.mkdir()
    (run_dir / "training_metrics.csv").write_text(
        "training_iteration,sampled_steps,episode_return_mean\n"
        "1,100,2.0\n"
        "2,200,4.0\n",
        encoding="utf-8",
    )
    summary = {
        "checkpoint": str(run_dir / "checkpoint"),
        "episodes": 50,
        "seed": evaluation_seed,
        "mean_return": 12.0 + training_seed,
        "std_return": 2.0,
        "mean_episode_length": 150.0,
    }
    (results_dir / f"{run_id}.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )


class RLLibEvaluationReportTests(unittest.TestCase):
    def test_load_runs_requires_all_six_comparable_evaluations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            for algorithm in ("ppo", "rainbow"):
                for training_seed in (0, 1, 2):
                    _write_run(results_dir, algorithm, training_seed, 100)

            runs = _load_runs(results_dir)

        self.assertEqual(len(runs), 6)
        self.assertEqual(
            [(run["algorithm"], run["training_seed"]) for run in runs],
            [
                ("ppo", 0),
                ("ppo", 1),
                ("ppo", 2),
                ("rainbow", 0),
                ("rainbow", 1),
                ("rainbow", 2),
            ],
        )

    def test_build_report_includes_training_and_evaluation_charts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory) / "evaluations"
            results_dir.mkdir()
            for algorithm in ("ppo", "rainbow"):
                for training_seed in (0, 1, 2):
                    _write_run(results_dir, algorithm, training_seed, 100)

            html_path, csv_path = build_evaluation_report(
                results_dir,
                Path(temporary_directory) / "report",
            )

            self.assertTrue(html_path.is_file())
            self.assertTrue(csv_path.is_file())
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("Retorno medio durante el entrenamiento", html)
            self.assertIn("Retorno greedy por checkpoint", html)

    def test_load_runs_rejects_mismatched_evaluation_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            for algorithm in ("ppo", "rainbow"):
                for training_seed in (0, 1, 2):
                    evaluation_seed = 101 if training_seed == 2 else 100
                    _write_run(
                        results_dir,
                        algorithm,
                        training_seed,
                        evaluation_seed,
                    )

            with self.assertRaisesRegex(ValueError, "same evaluation"):
                _load_runs(results_dir)


if __name__ == "__main__":
    unittest.main()
