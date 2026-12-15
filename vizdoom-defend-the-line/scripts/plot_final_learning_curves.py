import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from src.utils import resolve_stored_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


ALGORITHMS = ("dqn", "dueling", "ppo", "rainbow")
SEEDS = {0, 1, 2}
COLORS = {
    "dqn": "#1f77b4",
    "dueling": "#ff7f0e",
    "ppo": "#2ca02c",
    "rainbow": "#9467bd",
}
GRID_STEP = 1000
DQN_SMOOTHING_EPISODES = 20
RLLIB_SMOOTHING_ITERATIONS = 5


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing learning-curve data: {path}")
    with path.open(newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _rolling_mean(values: list[float], window: int) -> list[float]:
    result = []
    for index in range(len(values)):
        sample = values[max(0, index - window + 1) : index + 1]
        result.append(statistics.mean(sample))
    return result


def _load_model_curves(results_dir: Path) -> dict[str, dict[int, tuple[list[int], list[float]]]]:
    runs_path = results_dir / "comparison_runs.csv"
    rows = _read_csv(runs_path)
    if not rows:
        raise ValueError(f"No completed model runs in {runs_path}")

    observed: set[tuple[str, int]] = set()
    curves: dict[str, dict[int, tuple[list[int], list[float]]]] = {
        algorithm: {} for algorithm in ALGORITHMS
    }
    for row in rows:
        algorithm = row["algorithm"]
        seed = int(row["seed"])
        key = (algorithm, seed)
        if algorithm not in curves or seed not in SEEDS:
            raise ValueError(f"Unexpected model or seed in comparison CSV: {key}")
        if key in observed:
            raise ValueError(f"Duplicate model run in comparison CSV: {key}")
        observed.add(key)

        run_dir = resolve_stored_path(row["run_dir"], results_dir, PROJECT_ROOT)
        if algorithm in ("dqn", "dueling"):
            metrics_path = run_dir / f"{row['run_id']}.csv"
            metric_rows = _read_csv(metrics_path)
            steps = [int(metric["step"]) for metric in metric_rows]
            returns = [float(metric["episode_return"]) for metric in metric_rows]
            smoothed = _rolling_mean(returns, DQN_SMOOTHING_EPISODES)
        else:
            metrics_path = run_dir / "training_metrics.csv"
            metric_rows = _read_csv(metrics_path)
            valid_rows = [
                metric
                for metric in metric_rows
                if metric.get("episode_return_mean", "") != ""
            ]
            steps = [int(metric["sampled_steps"]) for metric in valid_rows]
            returns = [
                float(metric["episode_return_mean"]) for metric in valid_rows
            ]
            smoothed = _rolling_mean(returns, RLLIB_SMOOTHING_ITERATIONS)

        if not steps or len(steps) != len(smoothed):
            raise ValueError(f"No usable training curve for {algorithm}, seed {seed}")
        if any(not math.isfinite(value) for value in smoothed):
            raise ValueError(f"Non-finite training return for {algorithm}, seed {seed}")
        if any(left >= right for left, right in zip(steps, steps[1:])):
            raise ValueError(f"Training steps are not strictly increasing: {metrics_path}")
        curves[algorithm][seed] = (steps, smoothed)

    expected = {(algorithm, seed) for algorithm in ALGORITHMS for seed in SEEDS}
    if observed != expected:
        missing = sorted(expected - observed)
        raise ValueError(f"Comparison is missing model-seed runs: {missing}")
    return curves


def _load_random_baseline(results_dir: Path) -> dict[str, Any]:
    summary_path = results_dir / "random_baseline.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing random baseline summary: {summary_path}")
    with summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)
    episodes = _read_csv(results_dir / "random_baseline_episodes.csv")
    if len(episodes) != int(summary["episodes"]):
        raise ValueError("Random baseline episode CSV does not match its summary")
    observed_seeds = [int(row["seed"]) for row in episodes]
    expected_seeds = list(
        range(int(summary["seed"]), int(summary["seed"]) + int(summary["episodes"]))
    )
    if observed_seeds != expected_seeds:
        raise ValueError("Random baseline evaluation seeds are not consecutive")

    returns = [float(row["episode_return"]) for row in episodes]
    mean_return = statistics.mean(returns)
    std_return = statistics.pstdev(returns)
    if not math.isclose(mean_return, float(summary["mean_return"]), abs_tol=1e-8):
        raise ValueError("Random baseline episode returns do not match its summary")
    if not math.isclose(std_return, float(summary["std_return"]), abs_tol=1e-8):
        raise ValueError("Random baseline episode variability does not match its summary")
    return {
        "mean_return": mean_return,
        "std_return": std_return,
        "episodes": len(returns),
    }


def _interpolate(steps: list[int], values: list[float], target: int) -> float | None:
    if target < steps[0] or target > steps[-1]:
        return None
    for index, right_step in enumerate(steps):
        if right_step == target:
            return values[index]
        if right_step > target:
            left_step = steps[index - 1]
            left_value = values[index - 1]
            right_value = values[index]
            fraction = (target - left_step) / (right_step - left_step)
            return left_value + fraction * (right_value - left_value)
    return None


def _aggregate_curves(
    curves: dict[str, dict[int, tuple[list[int], list[float]]]],
    algorithms: tuple[str, ...],
) -> dict[str, list[dict[str, float | int]]]:
    common_last_step = min(
        steps[-1]
        for algorithm in algorithms
        for steps, _ in curves[algorithm].values()
    )
    final_grid_step = common_last_step // GRID_STEP * GRID_STEP
    grid = range(GRID_STEP, final_grid_step + 1, GRID_STEP)
    aggregated: dict[str, list[dict[str, float | int]]] = {}
    for algorithm in algorithms:
        points = []
        for step in grid:
            seed_returns = []
            for seed in sorted(SEEDS):
                steps, values = curves[algorithm][seed]
                interpolated = _interpolate(steps, values, step)
                if interpolated is not None:
                    seed_returns.append(interpolated)
            if len(seed_returns) != len(SEEDS):
                continue
            points.append(
                {
                    "sampled_steps": step,
                    "mean_return": statistics.mean(seed_returns),
                    "std_across_seeds": statistics.pstdev(seed_returns),
                    "n_seeds": len(seed_returns),
                }
            )
        if not points:
            raise ValueError(f"No common training steps for {algorithm}")
        aggregated[algorithm] = points
    return aggregated


def _rgba(hex_color: str, alpha: float) -> str:
    color = hex_color.lstrip("#")
    red, green, blue = (int(color[index : index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def _write_learning_curve(
    aggregated: dict[str, list[dict[str, float | int]]],
    algorithms: tuple[str, ...],
    random_baseline: dict[str, Any],
    output_path: Path,
    title: str,
) -> None:
    figure = go.Figure()
    first_points = aggregated[algorithms[0]]
    for algorithm in algorithms:
        points = aggregated[algorithm]
        x_values = [point["sampled_steps"] for point in points]
        means = [point["mean_return"] for point in points]
        deviations = [point["std_across_seeds"] for point in points]
        lower = [mean - deviation for mean, deviation in zip(means, deviations)]
        upper = [mean + deviation for mean, deviation in zip(means, deviations)]
        color = COLORS[algorithm]

        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=upper,
                mode="lines",
                line={"width": 0, "color": color},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=lower,
                mode="lines",
                line={"width": 0, "color": color},
                fill="tonexty",
                fillcolor=_rgba(color, 0.16),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=means,
                mode="lines",
                name=f"{algorithm.upper()} (3 training seeds)",
                line={"color": color, "width": 2.5},
                customdata=[
                    [point["std_across_seeds"], point["n_seeds"]]
                    for point in points
                ],
                hovertemplate=(
                    "%{x:,} environment steps"
                    "<br>mean training return=%{y:.2f}"
                    "<br>SD across seeds=%{customdata[0]:.2f}"
                    "<br>seeds=%{customdata[1]}<extra></extra>"
                ),
            )
        )

    random_name = (
        f"Random baseline (50 eval episodes; "
        f"mean={random_baseline['mean_return']:.2f})"
    )
    figure.add_trace(
        go.Scatter(
            x=[
                first_points[0]["sampled_steps"],
                max(point["sampled_steps"] for point in first_points),
            ],
            y=[random_baseline["mean_return"]] * 2,
            mode="lines",
            name=random_name,
            line={"color": "#444444", "width": 2, "dash": "dash"},
            customdata=[[random_baseline["std_return"]]] * 2,
            hovertemplate=(
                "Random evaluation baseline"
                "<br>mean return=%{y:.2f}"
                "<br>SD across evaluation episodes=%{customdata[0]:.2f}"
                "<br>episodes=50<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        title={
            "text": (
                f"{title}<br><sup>Mean across 3 training seeds; shaded area "
                "is ±1 SD. DQN/Dueling: 20-episode moving average; "
                "PPO/Rainbow: 5-iteration moving average of RLlib's reported "
                "episode_return_mean. These are training-rollout returns "
                "(DQN/Dueling use epsilon-greedy exploration), not final "
                "greedy scores. Random is a fixed evaluation reference, not "
                "a training curve.</sup>"
            )
        },
        xaxis_title="Environment steps",
        yaxis_title="Mean episode return",
        hovermode="x unified",
        legend_title="Method",
        template="plotly_white",
        height=750,
        width=1250,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(output_path, include_plotlyjs=True)


def build_learning_curve_reports(results_dir: Path) -> tuple[Path, Path, Path]:
    results_dir = results_dir.resolve()
    curves = _load_model_curves(results_dir)
    random_baseline = _load_random_baseline(results_dir)
    subsets = {
        "dqn_dueling_random": ("dqn", "dueling"),
        "all_models_random": ALGORITHMS,
    }
    csv_path = results_dir / "learning_curve_points.csv"
    csv_fields = (
        "comparison",
        "algorithm",
        "sampled_steps",
        "mean_return",
        "std_across_training_seeds",
        "n_training_seeds",
        "std_across_random_evaluation_episodes",
        "smoothing",
    )
    all_csv_rows = []
    output_paths: dict[str, Path] = {}
    for comparison, algorithms in subsets.items():
        aggregated = _aggregate_curves(curves, algorithms)
        output_path = results_dir / f"learning_curves_{comparison}.html"
        _write_learning_curve(
            aggregated,
            algorithms,
            random_baseline,
            output_path,
            (
                "DQN, Dueling and random baseline"
                if comparison == "dqn_dueling_random"
                else "DQN, Dueling, PPO, Rainbow and random baseline"
            ),
        )
        output_paths[comparison] = output_path
        for algorithm, points in aggregated.items():
            smoothing = (
                f"{DQN_SMOOTHING_EPISODES}-episode moving average"
                if algorithm in ("dqn", "dueling")
                else f"{RLLIB_SMOOTHING_ITERATIONS}-iteration moving average"
            )
            all_csv_rows.extend(
                {
                    "comparison": comparison,
                    "algorithm": algorithm,
                    "sampled_steps": point["sampled_steps"],
                    "mean_return": point["mean_return"],
                    "std_across_training_seeds": point["std_across_seeds"],
                    "n_training_seeds": point["n_seeds"],
                    "std_across_random_evaluation_episodes": "",
                    "smoothing": smoothing,
                }
                for point in points
            )
        baseline_max_step = max(
            point["sampled_steps"] for point in aggregated[algorithms[0]]
        )
        all_csv_rows.extend(
            {
                "comparison": comparison,
                "algorithm": "random",
                "sampled_steps": step,
                "mean_return": random_baseline["mean_return"],
                "std_across_training_seeds": "",
                "n_training_seeds": 0,
                "std_across_random_evaluation_episodes": random_baseline[
                    "std_return"
                ],
                "smoothing": "fixed 50-episode evaluation baseline",
            }
            for step in range(GRID_STEP, baseline_max_step + 1, GRID_STEP)
        )

    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(all_csv_rows)
    return (
        output_paths["dqn_dueling_random"],
        output_paths["all_models_random"],
        csv_path,
    )


def _find_latest_complete_results(results_root: Path) -> Path:
    candidates = sorted(
        results_root.glob("final_comparison_*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        runs_path = candidate / "comparison_runs.csv"
        baseline_path = candidate / "random_baseline.json"
        if runs_path.is_file() and baseline_path.is_file():
            rows = _read_csv(runs_path)
            observed = {(row["algorithm"], int(row["seed"])) for row in rows}
            expected = {(algorithm, seed) for algorithm in ALGORITHMS for seed in SEEDS}
            if observed == expected:
                return candidate
    raise FileNotFoundError(
        f"No complete final comparison found in {results_root}"
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Plot final DQN/Dueling and four-model learning curves."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="completed final-comparison directory; defaults to the latest one",
    )
    args = parser.parse_args()
    results_dir = args.results_dir or _find_latest_complete_results(
        project_root / "results" / "final_comparisons"
    )
    first, second, csv_path = build_learning_curve_reports(results_dir)
    print(f"DQN/Dueling + Random: {first}")
    print(f"All models + Random: {second}")
    print(f"Aggregated curve data: {csv_path}")


if __name__ == "__main__":
    main()
