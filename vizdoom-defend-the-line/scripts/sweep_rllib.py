import argparse
import csv
import itertools
import json
import math
import shutil
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

from scripts.train_rllib import ALGORITHMS, load_config, train


GRID_PARAMETERS = {"learning_rate", "gamma"}
RUN_FIELDS = [
    "algorithm",
    "learning_rate",
    "gamma",
    "seed",
    "requested_steps",
    "sampled_steps",
    "selection_mean_return",
    "selection_iterations",
    "duration_seconds",
    "run_id",
    "metrics_csv",
]


def load_sweep_config(
    config_path: Path,
    base_config_dir: Path | None = None,
) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    if not isinstance(raw_config, dict):
        raise ValueError(f"Sweep configuration must be a YAML mapping: {config_path}")

    algorithms = raw_config.get("algorithms")
    if not isinstance(algorithms, dict) or set(algorithms) != {"ppo", "rainbow"}:
        raise ValueError("algorithms must define exactly ppo and rainbow")

    steps = raw_config.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    seeds = raw_config.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique integers")
    selection_iterations = raw_config.get("selection_iterations", 10)
    if (
        not isinstance(selection_iterations, int)
        or isinstance(selection_iterations, bool)
        or selection_iterations < 1
    ):
        raise ValueError("selection_iterations must be a positive integer")
    output_dir = raw_config.get("output_dir", "results/rllib_sweeps")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a non-empty path string")

    base_dir = base_config_dir or config_path.parent
    normalized_algorithms = {}
    for algorithm, settings in algorithms.items():
        if not isinstance(settings, dict):
            raise ValueError(f"algorithms.{algorithm} must be a mapping")
        grid = settings.get("grid")
        if not isinstance(grid, dict) or set(grid) != GRID_PARAMETERS:
            raise ValueError(
                f"algorithms.{algorithm}.grid must define learning_rate and gamma"
            )
        for parameter, values in grid.items():
            if (
                not isinstance(values, list)
                or len(values) != 5
                or any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    for value in values
                )
                or len(set(values)) != 5
            ):
                raise ValueError(
                    f"algorithms.{algorithm}.grid.{parameter} "
                    "must contain exactly 5 unique numbers"
                )
        if any(value <= 0 for value in grid["learning_rate"]):
            raise ValueError(f"algorithms.{algorithm} learning rates must be positive")
        if any(not 0 <= value <= 1 for value in grid["gamma"]):
            raise ValueError(f"algorithms.{algorithm} gammas must be between 0 and 1")

        base_config_path = base_dir / ALGORITHMS[algorithm][1]
        base_config = load_config(base_config_path, algorithm)
        normalized_algorithms[algorithm] = {
            "base_config_path": base_config_path,
            "base_config": base_config,
            "grid": grid,
        }

    return {
        "algorithms": normalized_algorithms,
        "steps": steps,
        "seeds": seeds,
        "selection_iterations": selection_iterations,
        "output_dir": output_dir,
        "source_config_path": config_path.resolve(),
    }


def expand_grid(grid: dict[str, list[float]]) -> list[dict[str, float]]:
    parameters = list(grid)
    return [
        dict(zip(parameters, values))
        for values in itertools.product(*(grid[name] for name in parameters))
    ]


def _params_key(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _expected_keys(config: dict[str, Any]) -> set[tuple[str, str, int]]:
    return {
        (algorithm, _params_key(params), seed)
        for algorithm, settings in config["algorithms"].items()
        for params in expand_grid(settings["grid"])
        for seed in config["seeds"]
    }


def _read_completed_runs(
    runs_csv: Path,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if not runs_csv.is_file():
        raise FileNotFoundError(f"Missing RLlib sweep results: {runs_csv}")
    with runs_csv.open(newline="", encoding="utf-8") as runs_file:
        reader = csv.DictReader(runs_file)
        if reader.fieldnames is None or not set(RUN_FIELDS).issubset(
            reader.fieldnames
        ):
            raise ValueError(f"Invalid RLlib sweep results CSV: {runs_csv}")
        source_rows = list(reader)

    expected = _expected_keys(config)
    seen: set[tuple[str, str, int]] = set()
    parsed_rows = []
    for row in source_rows:
        params = {
            "learning_rate": float(row["learning_rate"]),
            "gamma": float(row["gamma"]),
        }
        key = (row["algorithm"], _params_key(params), int(row["seed"]))
        if key not in expected:
            raise ValueError(f"Existing RLlib sweep row is not in its config: {key}")
        if key in seen:
            raise ValueError(f"Duplicate completed RLlib sweep run: {key}")
        if int(row["requested_steps"]) != config["steps"]:
            raise ValueError(f"Existing run {key} has a different step budget")
        seen.add(key)
        parsed_rows.append(
            {
                **row,
                "learning_rate": params["learning_rate"],
                "gamma": params["gamma"],
                "seed": key[2],
                "requested_steps": int(row["requested_steps"]),
                "sampled_steps": int(row["sampled_steps"]),
                "selection_mean_return": float(row["selection_mean_return"]),
                "selection_iterations": int(row["selection_iterations"]),
                "duration_seconds": float(row["duration_seconds"]),
            }
        )
    return parsed_rows


def _selection_score(
    metrics_csv: Path,
    selection_iterations: int,
) -> tuple[float, int]:
    with metrics_csv.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    returns = []
    for row in rows:
        value = row.get("episode_return_mean", "")
        if value:
            score = float(value)
            if math.isfinite(score):
                returns.append(score)
    if not returns:
        raise RuntimeError(
            "RLlib did not report episode_return_mean in training metrics: "
            f"{metrics_csv}"
        )
    selected = returns[-selection_iterations:]
    return statistics.mean(selected), len(selected)


def _summarize_runs(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["algorithm"], _params_key({
            "learning_rate": row["learning_rate"],
            "gamma": row["gamma"],
        }))].append(row)

    summaries = []
    for (algorithm, params_json), rows in grouped.items():
        params = json.loads(params_json)
        scores = [row["selection_mean_return"] for row in rows]
        summaries.append(
            {
                "algorithm": algorithm,
                "learning_rate": params["learning_rate"],
                "gamma": params["gamma"],
                "seeds": ";".join(str(row["seed"]) for row in rows),
                "n_seeds": len(rows),
                "mean_selection_return": statistics.mean(scores),
                "std_return_across_seeds": (
                    statistics.stdev(scores) if len(scores) > 1 else ""
                ),
                "mean_duration_seconds": statistics.mean(
                    row["duration_seconds"] for row in rows
                ),
            }
        )
    return summaries


def _write_summary_csv(summaries: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "algorithm",
        "learning_rate",
        "gamma",
        "seeds",
        "n_seeds",
        "mean_selection_return",
        "std_return_across_seeds",
        "mean_duration_seconds",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)


def _write_heatmap(
    summaries: list[dict[str, Any]],
    config: dict[str, Any],
    output_path: Path,
) -> None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("PPO", "Rainbow"),
    )
    all_scores = [row["mean_selection_return"] for row in summaries]
    color_min = min(all_scores) if all_scores else None
    color_max = max(all_scores) if all_scores else None

    for column, algorithm in enumerate(("ppo", "rainbow"), start=1):
        grid = config["algorithms"][algorithm]["grid"]
        learning_rates = grid["learning_rate"]
        gammas = grid["gamma"]
        score_by_config = {
            (row["learning_rate"], row["gamma"]): row["mean_selection_return"]
            for row in summaries
            if row["algorithm"] == algorithm
        }
        scores = [
            [score_by_config.get((learning_rate, gamma)) for gamma in gammas]
            for learning_rate in learning_rates
        ]
        fig.add_trace(
            go.Heatmap(
                x=[f"{gamma:g}" for gamma in gammas],
                y=[f"{learning_rate:g}" for learning_rate in learning_rates],
                z=scores,
                coloraxis="coloraxis",
                hovertemplate=(
                    "gamma=%{x}<br>learning_rate=%{y}"
                    "<br>mean return=%{z:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=column,
        )
        fig.update_xaxes(title_text="Gamma", row=1, col=column)
        fig.update_yaxes(title_text="Learning rate", row=1, col=column)

    fig.update_layout(
        title="RLlib hyperparameter sweep: mean of last training iterations",
        coloraxis={
            "cmin": color_min,
            "cmax": color_max,
            "colorbar": {"title": "Mean return"},
        },
        height=650,
        width=1250,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)


def write_sweep_reports(
    sweep_dir: Path,
    config: dict[str, Any],
    run_rows: list[dict[str, Any]],
) -> None:
    summaries = _summarize_runs(run_rows)
    summary_path = sweep_dir / "sweep_summary.csv"
    heatmap_path = sweep_dir / "sweep_heatmap.html"
    _write_summary_csv(summaries, summary_path)
    _write_heatmap(summaries, config, heatmap_path)

    print(f"\nPer-seed results: {sweep_dir / 'sweep_runs.csv'}")
    print(f"Aggregated results: {summary_path}")
    print(f"Heatmap: {heatmap_path}")
    for algorithm in ("ppo", "rainbow"):
        candidates = [row for row in summaries if row["algorithm"] == algorithm]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: row["mean_selection_return"])
        print(
            f"Best {algorithm}: learning_rate={best['learning_rate']:g}, "
            f"gamma={best['gamma']:g}, "
            f"mean return={best['mean_selection_return']:.2f}, "
            f"std across seeds={best['std_return_across_seeds'] or 0.0:.2f}"
        )


def _save_sweep_snapshot(
    config_path: Path,
    config: dict[str, Any],
    sweep_dir: Path,
) -> None:
    shutil.copyfile(config_path, sweep_dir / "sweep_config.yaml")
    base_config_dir = sweep_dir / "base_configs"
    base_config_dir.mkdir()
    for algorithm, settings in config["algorithms"].items():
        shutil.copyfile(
            settings["base_config_path"],
            base_config_dir / ALGORITHMS[algorithm][1],
        )


def run_sweep(
    config: dict[str, Any],
    sweep_dir: Path,
    *,
    resume: bool = False,
) -> Path:
    if resume:
        sweep_dir = sweep_dir.resolve()
        if not (sweep_dir / "base_configs").is_dir():
            raise FileNotFoundError(f"Missing base config snapshot in {sweep_dir}")
        if not (sweep_dir / "runs").is_dir():
            raise FileNotFoundError(f"Missing runs directory in {sweep_dir}")
        run_rows = _read_completed_runs(sweep_dir / "sweep_runs.csv", config)
    else:
        sweep_dir.mkdir(parents=True, exist_ok=False)
        (sweep_dir / "runs").mkdir()
        _save_sweep_snapshot(
            config["source_config_path"],
            config,
            sweep_dir,
        )
        run_rows = []

    total_runs = len(_expected_keys(config))
    completed = {
        (
            row["algorithm"],
            _params_key(
                {
                    "learning_rate": row["learning_rate"],
                    "gamma": row["gamma"],
                }
            ),
            row["seed"],
        )
        for row in run_rows
    }
    remaining = total_runs - len(completed)
    print(
        f"{'Resuming' if resume else 'Starting'} {sweep_dir}: "
        f"{len(completed)}/{total_runs} runs complete; "
        f"{remaining} runs and {remaining * config['steps']:,} steps remain."
    )

    runs_csv = sweep_dir / "sweep_runs.csv"
    mode = "a" if resume else "w"
    with runs_csv.open(mode, newline="", encoding="utf-8") as runs_file:
        writer = csv.DictWriter(runs_file, fieldnames=RUN_FIELDS)
        if not resume:
            writer.writeheader()
            runs_file.flush()

        for algorithm, settings in config["algorithms"].items():
            for params in expand_grid(settings["grid"]):
                params_json = _params_key(params)
                for seed in config["seeds"]:
                    key = (algorithm, params_json, seed)
                    if key in completed:
                        continue

                    training_config = {
                        **settings["base_config"],
                        "steps": config["steps"],
                        "seed": seed,
                        "training": {
                            **settings["base_config"]["training"],
                            **params,
                        },
                    }
                    print(
                        f"\nRun {len(completed) + 1}/{total_runs}: {algorithm}, "
                        f"learning_rate={params['learning_rate']:g}, "
                        f"gamma={params['gamma']:g}, seed={seed}"
                    )
                    run_dir = train(
                        algorithm,
                        training_config,
                        config["steps"],
                        seed,
                        sweep_dir / "runs",
                        save_checkpoint=False,
                    )
                    metrics_path = run_dir / "training_metrics.csv"
                    selection_score, iterations_used = _selection_score(
                        metrics_path,
                        config["selection_iterations"],
                    )
                    with (run_dir / "metadata.json").open(
                        encoding="utf-8"
                    ) as metadata_file:
                        metadata = json.load(metadata_file)
                    row = {
                        "algorithm": algorithm,
                        "learning_rate": params["learning_rate"],
                        "gamma": params["gamma"],
                        "seed": seed,
                        "requested_steps": config["steps"],
                        "sampled_steps": metadata["sampled_steps"],
                        "selection_mean_return": selection_score,
                        "selection_iterations": iterations_used,
                        "duration_seconds": metadata["duration_seconds"],
                        "run_id": metadata["run_id"],
                        "metrics_csv": str(metrics_path.resolve()),
                    }
                    writer.writerow(row)
                    runs_file.flush()
                    run_rows.append(row)
                    completed.add(key)

    write_sweep_reports(sweep_dir, config, run_rows)
    return sweep_dir


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Sweep PPO and Rainbow hyperparameters using Ray RLlib."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "sweep_rllib.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the run count and step budget without starting Ray",
    )
    args = parser.parse_args()
    if args.resume is not None and args.output_dir is not None:
        parser.error("--output-dir cannot be used with --resume")

    if args.resume is not None:
        sweep_dir = args.resume.resolve()
        config_path = sweep_dir / "sweep_config.yaml"
        base_config_dir = sweep_dir / "base_configs"
        if not config_path.is_file():
            parser.error(f"Missing saved sweep config: {config_path}")
        config = load_sweep_config(config_path, base_config_dir)
    else:
        config_path = args.config.resolve()
        config = load_sweep_config(config_path)
        output_root = args.output_dir or (
            project_root / config["output_dir"]
        )
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        sweep_dir = output_root.resolve() / f"rllib_sweep_{timestamp}"

    total_runs = len(_expected_keys(config))
    if args.dry_run:
        completed_count = 0
        if args.resume is not None:
            completed_count = len(
                _read_completed_runs(sweep_dir / "sweep_runs.csv", config)
            )
        remaining = total_runs - completed_count
        print(
            f"{completed_count}/{total_runs} runs complete; "
            f"{remaining} runs and {remaining * config['steps']:,} steps remain."
        )
        return

    run_sweep(config, sweep_dir, resume=args.resume is not None)


if __name__ == "__main__":
    main()
