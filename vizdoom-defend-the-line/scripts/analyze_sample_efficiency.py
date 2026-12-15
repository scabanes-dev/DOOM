import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Any

from src.utils import resolve_stored_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


ALGORITHMS = ("dqn", "dueling", "ppo", "rainbow")
SEEDS = {0, 1, 2}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing sample-efficiency data: {path}")
    with path.open(newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _training_points(
    algorithm: str,
    run: dict[str, str],
    results_dir: Path,
) -> list[tuple[int, float]]:
    run_dir = resolve_stored_path(run["run_dir"], results_dir, PROJECT_ROOT)
    if algorithm in ("dqn", "dueling"):
        metrics_path = run_dir / f"{run['run_id']}.csv"
        rows = _read_csv(metrics_path)
        points = [
            (int(row["step"]), float(row["episode_return"]))
            for row in rows
            if row.get("episode_return", "") != ""
        ]
    else:
        metrics_path = run_dir / "training_metrics.csv"
        rows = _read_csv(metrics_path)
        points = [
            (int(row["sampled_steps"]), float(row["episode_return_mean"]))
            for row in rows
            if row.get("episode_return_mean", "") != ""
        ]
    if not points:
        raise ValueError(f"No training returns found for {algorithm}: {metrics_path}")
    if any(not math.isfinite(value) for _, value in points):
        raise ValueError(f"Non-finite training return in {metrics_path}")
    if any(left[0] >= right[0] for left, right in zip(points, points[1:])):
        raise ValueError(f"Training steps are not strictly increasing: {metrics_path}")
    return points


def _bin_means(
    points: list[tuple[int, float]],
    total_steps: int,
    bin_size: int,
) -> list[tuple[int, float | None]]:
    bins = []
    for lower in range(0, total_steps, bin_size):
        upper = min(lower + bin_size, total_steps)
        values = [
            value
            for step, value in points
            if lower < step <= upper
        ]
        bins.append((upper, statistics.mean(values) if values else None))
    return bins


def first_sustained_crossing(
    bins: list[tuple[int, float | None]],
    threshold: float,
    consecutive_bins: int,
) -> int | None:
    if consecutive_bins < 1:
        raise ValueError("consecutive_bins must be positive")
    qualifying = 0
    for upper_step, mean_return in bins:
        if mean_return is not None and mean_return >= threshold:
            qualifying += 1
            if qualifying >= consecutive_bins:
                return upper_step
        else:
            qualifying = 0
    return None


def analyze_sample_efficiency(
    results_dir: Path,
    *,
    threshold: float,
    bin_size: int,
    consecutive_bins: int,
) -> tuple[Path, list[dict[str, Any]]]:
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if bin_size < 1:
        raise ValueError("bin_size must be positive")
    if consecutive_bins < 1:
        raise ValueError("consecutive_bins must be positive")

    runs_path = results_dir / "comparison_runs.csv"
    runs = _read_csv(runs_path)
    if not runs:
        raise ValueError(f"No completed comparison runs in {runs_path}")
    run_keys = {(row["algorithm"], int(row["seed"])) for row in runs}
    expected = {(algorithm, seed) for algorithm in ALGORITHMS for seed in SEEDS}
    if run_keys != expected:
        raise ValueError(
            f"Expected all {len(expected)} model-seed runs; found {len(run_keys)}"
        )

    seed_rows = []
    for run in runs:
        algorithm = run["algorithm"]
        seed = int(run["seed"])
        total_steps = int(run["steps"])
        bins = _bin_means(
            _training_points(algorithm, run, results_dir),
            total_steps,
            bin_size,
        )
        crossing = first_sustained_crossing(
            bins,
            threshold,
            consecutive_bins,
        )
        seed_rows.append(
            {
                "row_type": "training_seed",
                "algorithm": algorithm,
                "seed": seed,
                "threshold_return": threshold,
                "bin_size_steps": bin_size,
                "consecutive_bins_required": consecutive_bins,
                "sustained_steps": bin_size * consecutive_bins,
                "steps_to_threshold": crossing if crossing is not None else "",
                "reached": crossing is not None,
                "n_training_seeds": 1,
                "mean_steps_across_reached_seeds": "",
                "std_steps_across_reached_seeds": "",
                "seed_steps": "",
            }
        )

    summaries = []
    for algorithm in ALGORITHMS:
        selected = [
            row for row in seed_rows if row["algorithm"] == algorithm
        ]
        reached_steps = [
            int(row["steps_to_threshold"])
            for row in selected
            if row["reached"]
        ]
        summaries.append(
            {
                "row_type": "algorithm_summary",
                "algorithm": algorithm,
                "seed": "",
                "threshold_return": threshold,
                "bin_size_steps": bin_size,
                "consecutive_bins_required": consecutive_bins,
                "sustained_steps": bin_size * consecutive_bins,
                "steps_to_threshold": "",
                "reached": len(reached_steps) == len(SEEDS),
                "n_training_seeds": len(reached_steps),
                "mean_steps_across_reached_seeds": (
                    statistics.mean(reached_steps) if reached_steps else ""
                ),
                "std_steps_across_reached_seeds": (
                    statistics.stdev(reached_steps) if len(reached_steps) > 1 else ""
                ),
                "seed_steps": ";".join(
                    f"{row['seed']}:{row['steps_to_threshold'] or 'not reached'}"
                    for row in selected
                ),
            }
        )

    output_path = results_dir / "sample_efficiency_posthoc.csv"
    fields = (
        "row_type",
        "algorithm",
        "seed",
        "threshold_return",
        "bin_size_steps",
        "consecutive_bins_required",
        "sustained_steps",
        "steps_to_threshold",
        "reached",
        "n_training_seeds",
        "mean_steps_across_reached_seeds",
        "std_steps_across_reached_seeds",
        "seed_steps",
    )
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(seed_rows)
        writer.writerows(summaries)
    return output_path, summaries


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Retrospectively calculate sample efficiency from completed "
            "training runs."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=(
            project_root
            / "results"
            / "final_comparisons"
            / "final_comparison_20261213_224301_579769"
        ),
    )
    parser.add_argument("--threshold", type=float, default=15.0)
    parser.add_argument("--bin-size", type=int, default=5000)
    parser.add_argument("--consecutive-bins", type=int, default=2)
    args = parser.parse_args()

    output_path, summaries = analyze_sample_efficiency(
        args.results_dir.resolve(),
        threshold=args.threshold,
        bin_size=args.bin_size,
        consecutive_bins=args.consecutive_bins,
    )
    print(
        f"Retrospective criterion: training-bin mean return >= {args.threshold:g} "
        f"for {args.consecutive_bins} consecutive {args.bin_size:,}-step bins."
    )
    for row in summaries:
        mean_steps = row["mean_steps_across_reached_seeds"]
        std_steps = row["std_steps_across_reached_seeds"]
        if mean_steps == "":
            result = "not reached in any seed"
        else:
            result = (
                f"{mean_steps:,.0f} steps on average among "
                f"{row['n_training_seeds']}/{len(SEEDS)} seeds"
            )
            if std_steps != "":
                result += f" (SD {std_steps:,.0f})"
        print(f"{row['algorithm'].upper()}: {result}")
    print(f"Per-seed results: {output_path}")


if __name__ == "__main__":
    main()
