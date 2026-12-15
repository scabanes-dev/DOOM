import csv
import tempfile
import unittest
from pathlib import Path

from scripts.run_final_comparison import (
    ALGORITHMS,
    _summaries,
    load_config,
    write_reports,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FinalModelComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(
            PROJECT_ROOT / "configs" / "final_model_comparison.yaml"
        )

    def test_config_uses_four_models_three_seeds_and_common_evaluation(self) -> None:
        self.assertEqual(tuple(self.config["models"]), ALGORITHMS)
        self.assertEqual(self.config["seeds"], [0, 1, 2])
        self.assertEqual(self.config["steps"], 50_000)
        self.assertEqual(self.config["evaluation_episodes"], 50)
        self.assertEqual(self.config["evaluation_seed"], 200)
        self.assertEqual(
            self.config["models"]["dqn"]["architecture"]["conv_filters"],
            [[32, 8, 4], [64, 3, 2], [64, 3, 1], [64, 3, 1]],
        )
        self.assertEqual(
            self.config["models"]["dueling"]["architecture"]["conv_filters"],
            [[64, 8, 4], [128, 3, 2], [128, 3, 1]],
        )
        self.assertEqual(
            self.config["models"]["ppo"]["architecture"]["conv_filters"],
            [[32, 6, 3], [64, 4, 2]],
        )
        self.assertEqual(
            self.config["models"]["rainbow"]["architecture"]["conv_filters"],
            [[64, 8, 4], [128, 3, 2], [128, 3, 1]],
        )

    def test_summary_and_report_cover_each_algorithm_and_training_seed(self) -> None:
        rows = []
        for algorithm_index, algorithm in enumerate(ALGORITHMS):
            for seed in (0, 1, 2):
                rows.append(
                    {
                        "algorithm": algorithm,
                        "seed": seed,
                        "evaluation_seed": 200,
                        "evaluation_episodes": 50,
                        "mean_eval_return": float(algorithm_index + seed),
                        "std_eval_return": 2.0,
                        "learning_rate": 0.0001,
                        "gamma": 0.99,
                        "architecture": {"conv_filters": [], "head_size": 512},
                    }
                )

        summaries = _summaries(rows)
        self.assertEqual(len(summaries), 4)
        self.assertAlmostEqual(summaries[0]["mean_return"], 1.0)
        self.assertAlmostEqual(summaries[0]["std_return_across_training_seeds"], 1.0)

        with tempfile.TemporaryDirectory() as temporary_directory:
            baseline = {
                "algorithm": "random",
                "evaluation_seed": 200,
                "evaluation_episodes": 50,
                "mean_eval_return": 8.0,
                "std_eval_return": 2.5,
            }
            html_path, csv_path = write_reports(
                Path(temporary_directory),
                rows,
                baseline,
            )
            self.assertTrue(html_path.is_file())
            self.assertTrue(csv_path.is_file())
            self.assertIn("Random baseline", html_path.read_text(encoding="utf-8"))
            with csv_path.open(newline="", encoding="utf-8") as summary_file:
                report_rows = list(csv.DictReader(summary_file))
            self.assertEqual(
                sum(row["row_type"] == "algorithm_summary" for row in report_rows),
                4,
            )
            self.assertEqual(
                sum(row["row_type"] == "checkpoint" for row in report_rows),
                12,
            )
            random_rows = [row for row in report_rows if row["row_type"] == "random_baseline"]
            self.assertEqual(len(random_rows), 1)
            self.assertEqual(random_rows[0]["algorithm"], "random")


if __name__ == "__main__":
    unittest.main()
