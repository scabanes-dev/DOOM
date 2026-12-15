import json
import tempfile
import unittest
from pathlib import Path

from scripts.plot_rllib_training_results import build_training_report


class RLLibTrainingReportTests(unittest.TestCase):
    def test_build_report_uses_saved_training_metrics_for_all_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            runs_dir = Path(temporary_directory) / "runs"
            runs_dir.mkdir()
            for algorithm in ("ppo", "rainbow"):
                for seed in (0, 1, 2):
                    run_id = f"{algorithm}_test_seed{seed}"
                    run_dir = runs_dir / run_id
                    run_dir.mkdir()
                    (run_dir / "metadata.json").write_text(
                        json.dumps(
                            {
                                "algorithm": algorithm,
                                "seed": seed,
                                "run_id": run_id,
                            }
                        ),
                        encoding="utf-8",
                    )
                    (run_dir / "training_metrics.csv").write_text(
                        "training_iteration,sampled_steps,episode_return_mean,"
                        "episode_len_mean,time_this_iter_s\n"
                        "1,100,2.0,50.0,1.0\n"
                        "2,200,4.0,60.0,1.5\n",
                        encoding="utf-8",
                    )

            output_path = build_training_report(
                runs_dir,
                Path(temporary_directory) / "training.html",
            )

            self.assertTrue(output_path.is_file())
            html = output_path.read_text(encoding="utf-8")
            self.assertIn("Retorno medio durante el entrenamiento", html)
            self.assertIn("Longitud media de episodio", html)
            self.assertIn("Tiempo por iteraci", html)
