import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.plot_final_learning_curves import build_learning_curve_reports


class FinalLearningCurveTests(unittest.TestCase):
    def test_builds_both_comparisons_from_three_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            runs = []
            for algorithm in ("dqn", "dueling", "ppo", "rainbow"):
                algorithm_dir = results_dir / "runs" / algorithm
                algorithm_dir.mkdir(parents=True)
                for seed in range(3):
                    run_id = f"{algorithm}_test_seed{seed}"
                    run_dir = algorithm_dir
                    if algorithm in ("dqn", "dueling"):
                        with (run_dir / f"{run_id}.csv").open(
                            "w",
                            newline="",
                            encoding="utf-8",
                        ) as metrics_file:
                            writer = csv.DictWriter(
                                metrics_file,
                                fieldnames=("episode", "step", "episode_return"),
                            )
                            writer.writeheader()
                            writer.writerows(
                                [
                                    {
                                        "episode": 1,
                                        "step": 1000,
                                        "episode_return": 2 + seed,
                                    },
                                    {
                                        "episode": 2,
                                        "step": 2000,
                                        "episode_return": 4 + seed,
                                    },
                                    {
                                        "episode": 3,
                                        "step": 3000,
                                        "episode_return": 6 + seed,
                                    },
                                ]
                            )
                    else:
                        run_dir = algorithm_dir / run_id
                        run_dir.mkdir()
                        with (run_dir / "training_metrics.csv").open(
                            "w",
                            newline="",
                            encoding="utf-8",
                        ) as metrics_file:
                            writer = csv.DictWriter(
                                metrics_file,
                                fieldnames=(
                                    "training_iteration",
                                    "sampled_steps",
                                    "episode_return_mean",
                                ),
                            )
                            writer.writeheader()
                            writer.writerows(
                                [
                                    {
                                        "training_iteration": 1,
                                        "sampled_steps": 1000,
                                        "episode_return_mean": 3 + seed,
                                    },
                                    {
                                        "training_iteration": 2,
                                        "sampled_steps": 2000,
                                        "episode_return_mean": 5 + seed,
                                    },
                                    {
                                        "training_iteration": 3,
                                        "sampled_steps": 3000,
                                        "episode_return_mean": 7 + seed,
                                    },
                                ]
                            )
                    runs.append(
                        {
                            "algorithm": algorithm,
                            "seed": seed,
                            "run_id": run_id,
                            "run_dir": str(run_dir),
                        }
                    )

            with (results_dir / "comparison_runs.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as runs_file:
                writer = csv.DictWriter(
                    runs_file,
                    fieldnames=("algorithm", "seed", "run_id", "run_dir"),
                )
                writer.writeheader()
                writer.writerows(runs)

            episode_rows = [
                {"episode": episode, "seed": 199 + episode, "episode_return": episode}
                for episode in range(1, 51)
            ]
            with (results_dir / "random_baseline_episodes.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as baseline_file:
                writer = csv.DictWriter(
                    baseline_file,
                    fieldnames=("episode", "seed", "episode_return"),
                )
                writer.writeheader()
                writer.writerows(episode_rows)
            returns = [float(row["episode_return"]) for row in episode_rows]
            mean_return = sum(returns) / len(returns)
            variance = sum((value - mean_return) ** 2 for value in returns) / len(
                returns
            )
            (results_dir / "random_baseline.json").write_text(
                json.dumps(
                    {
                        "episodes": 50,
                        "seed": 200,
                        "mean_return": mean_return,
                        "std_return": variance**0.5,
                    }
                ),
                encoding="utf-8",
            )

            first, second, points_csv = build_learning_curve_reports(results_dir)

            self.assertTrue(first.is_file())
            self.assertTrue(second.is_file())
            self.assertTrue(points_csv.is_file())
            self.assertIn("DQN (3 training seeds)", first.read_text(encoding="utf-8"))
            self.assertIn("Random baseline", first.read_text(encoding="utf-8"))
            self.assertIn("RAINBOW (3 training seeds)", second.read_text(encoding="utf-8"))
            with points_csv.open(newline="", encoding="utf-8") as points_file:
                points = list(csv.DictReader(points_file))
            self.assertTrue(any(row["algorithm"] == "random" for row in points))
            self.assertTrue(any(row["algorithm"] == "ppo" for row in points))


if __name__ == "__main__":
    unittest.main()
