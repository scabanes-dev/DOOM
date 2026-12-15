import argparse
import csv
import itertools
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

from scripts.train import TrainingResult, train
from src.utils import resolve_stored_path, to_portable_path


ALGORITHMS = {"dqn", "dueling"}
GRID_PARAMETERS = {"learning_rate", "gamma"}
BASE_PARAMETERS = {
    "buffer_size",
    "batch_size",
    "learning_starts",
    "target_update_freq",
    "epsilon_decay_steps",
    "min_epsilon",
}


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Sweep config must be a YAML mapping: {config_path}")
    return validate_config(config)


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    algorithms = config.get("algorithms")
    if (
        not isinstance(algorithms, list)
        or not algorithms
        or any(algorithm not in ALGORITHMS for algorithm in algorithms)
        or len(set(algorithms)) != len(algorithms)
    ):
        raise ValueError("algorithms must contain unique values from dqn and dueling")

    seeds = config.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique integers")

    steps = config.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    selection_episodes = config.get("selection_episodes", 10)
    if (
        not isinstance(selection_episodes, int)
        or isinstance(selection_episodes, bool)
        or selection_episodes < 1
    ):
        raise ValueError("selection_episodes must be a positive integer")

    grid = config.get("grid")
    if not isinstance(grid, dict) or set(grid) != GRID_PARAMETERS:
        raise ValueError("grid must define learning_rate and gamma")
    for parameter, values in grid.items():
        if (
            not isinstance(values, list)
            or len(values) < 5
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in values
            )
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"grid.{parameter} must contain at least 5 unique numbers")
    if any(value <= 0 for value in grid["learning_rate"]):
        raise ValueError("all learning_rate values must be positive")
    if any(not 0 <= value <= 1 for value in grid["gamma"]):
        raise ValueError("all gamma values must be between 0 and 1")

    base = config.get("base", {})
    if not isinstance(base, dict) or set(base) - BASE_PARAMETERS:
        raise ValueError(f"base may only define: {', '.join(sorted(BASE_PARAMETERS))}")
    defaults = {
        "buffer_size": 5_000,
        "batch_size": 128,
        "learning_starts": 1_000,
        "target_update_freq": 1_000,
        "epsilon_decay_steps": 40_000,
        "min_epsilon": 0.05,
    }
    defaults.update(base)
    for parameter in (
        "buffer_size",
        "batch_size",
        "learning_starts",
        "target_update_freq",
        "epsilon_decay_steps",
    ):
        value = defaults[parameter]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"base.{parameter} must be a positive integer")
    if defaults["buffer_size"] < defaults["batch_size"]:
        raise ValueError("base.buffer_size must be at least base.batch_size")
    if defaults["learning_starts"] < defaults["batch_size"]:
        raise ValueError("base.learning_starts must be at least base.batch_size")
    if (
        not isinstance(defaults["min_epsilon"], (int, float))
        or not math.isfinite(defaults["min_epsilon"])
        or not 0 <= defaults["min_epsilon"] <= 1
    ):
        raise ValueError("base.min_epsilon must be between 0 and 1")

    output_dir = config.get("output_dir", "results/sweeps")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a non-empty path string")

    return {
        **config,
        "algorithms": algorithms,
        "steps": steps,
        "seeds": seeds,
        "selection_episodes": selection_episodes,
        "grid": grid,
        "base": defaults,
        "output_dir": output_dir,
    }


def expand_grid(grid: dict[str, list[float]]) -> list[dict[str, float]]:
    parameters = list(grid)
    return [
        dict(zip(parameters, values))
        for values in itertools.product(*(grid[name] for name in parameters))
    ]


def read_completed_runs(
    runs_csv: Path,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if not runs_csv.is_file():
        raise FileNotFoundError(f"Cannot resume without sweep results: {runs_csv}")

    with runs_csv.open(newline="", encoding="utf-8") as runs_file:
        reader = csv.DictReader(runs_file)
        required_fields = {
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
        }
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"Invalid sweep results CSV: {runs_csv}")
        rows = list(reader)

    expected_keys = {
        (algorithm, float(combination["learning_rate"]), float(combination["gamma"]), seed)
        for algorithm in config["algorithms"]
        for combination in expand_grid(config["grid"])
        for seed in config["seeds"]
    }
    completed_keys: set[tuple[str, float, float, int]] = set()
    parsed_rows = []
    for row in rows:
        key = (
            row["algorithm"],
            float(row["learning_rate"]),
            float(row["gamma"]),
            int(row["seed"]),
        )
        if key not in expected_keys:
            raise ValueError(
                "Existing sweep results do not match this configuration: "
                f"{key}"
            )
        if key in completed_keys:
            raise ValueError(f"Duplicate completed sweep run: {key}")
        if int(row["steps"]) != config["steps"]:
            raise ValueError(
                f"Existing run {key} has {row['steps']} steps; "
                f"expected {config['steps']}"
            )
        completed_keys.add(key)
        parsed_rows.append(
            {
                **row,
                "learning_rate": key[1],
                "gamma": key[2],
                "seed": key[3],
                "steps": int(row["steps"]),
                "episodes_completed": int(row["episodes_completed"]),
                "mean_return_last_episodes": float(
                    row["mean_return_last_episodes"]
                ),
                "duration_seconds": float(row["duration_seconds"]),
            }
        )
    return parsed_rows


def create_heatmap(
    summary_rows: list[dict[str, Any]],
    algorithms: list[str],
    learning_rates: list[float],
    gammas: list[float],
    output_path: Path,
) -> None:
    summary_by_config = {
        (row["algorithm"], row["learning_rate"], row["gamma"]): row
        for row in summary_rows
    }
    fig = make_subplots(
        rows=1,
        cols=len(algorithms),
        subplot_titles=[algorithm.upper() for algorithm in algorithms],
    )
    x_labels = [f"{gamma:g}" for gamma in gammas]
    y_labels = [f"{learning_rate:g}" for learning_rate in learning_rates]

    for column, algorithm in enumerate(algorithms, start=1):
        z_values = []
        for learning_rate in learning_rates:
            row_values = []
            for gamma in gammas:
                row = summary_by_config.get((algorithm, learning_rate, gamma))
                row_values.append(
                    row["mean_return_last_episodes"] if row is not None else None
                )
            z_values.append(row_values)
        fig.add_trace(
            go.Heatmap(
                x=x_labels,
                y=y_labels,
                z=z_values,
                coloraxis="coloraxis",
                hovertemplate=(
                    "gamma=%{x}<br>learning_rate=%{y}"
                    "<br>mean return=%{z:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=column,
        )

    fig.update_xaxes(title_text="Gamma")
    fig.update_yaxes(title_text="Learning rate")
    fig.update_layout(
        title="Hyperparameter sweep: mean training return",
        coloraxis={"colorbar": {"title": "Mean return"}},
        height=600,
        width=max(800, 600 * len(algorithms)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)


def _read_training_curve(
    metrics_path: str,
    project_root: Path,
) -> tuple[np.ndarray, np.ndarray]:
    path = resolve_stored_path(metrics_path, project_root)
    if not path.is_file():
        raise FileNotFoundError(f"Missing training metrics CSV: {path}")
    with path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"No complete episodes found in training metrics: {path}")

    steps = np.asarray([int(row["step"]) for row in rows], dtype=float)
    returns = [float(row["episode_return"]) for row in rows]
    if np.any(np.diff(steps) <= 0):
        raise ValueError(f"Training steps must be strictly increasing: {path}")
    smoothed_returns = np.asarray(
        [
            statistics.mean(returns[max(0, index - 9) : index + 1])
            for index in range(len(returns))
        ]
    )
    return steps, smoothed_returns


def create_finalist_comparison(
    summary_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, dict[str, Any]]:
    project_root = Path(__file__).resolve().parents[1]
    finalists = {
        algorithm: max(
            (row for row in summary_rows if row["algorithm"] == algorithm),
            key=lambda row: row["mean_return_last_episodes"],
        )
        for algorithm in sorted({row["algorithm"] for row in summary_rows})
    }
    if not finalists:
        raise ValueError("Cannot compare sweep results without summary rows")

    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.16,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            "Curvas de entrenamiento de la mejor configuración por algoritmo",
            "Retorno medio de los últimos 10 episodios completos",
        ),
    )
    colors = {
        "dqn": ("#1f77b4", "rgba(31,119,180,0.14)"),
        "dueling": ("#ff7f0e", "rgba(255,127,14,0.14)"),
    }

    for algorithm, summary in finalists.items():
        finalist_runs = [
            row
            for row in run_rows
            if row["algorithm"] == algorithm
            and row["learning_rate"] == summary["learning_rate"]
            and row["gamma"] == summary["gamma"]
        ]
        if len(finalist_runs) != summary["n_seeds"]:
            raise ValueError(
                f"Expected {summary['n_seeds']} runs for {algorithm} finalist, "
                f"found {len(finalist_runs)}"
            )
        curves = [
            _read_training_curve(row["metrics_csv"], project_root)
            for row in finalist_runs
        ]
        first_common_step = max(steps[0] for steps, _ in curves)
        last_common_step = min(steps[-1] for steps, _ in curves)
        if first_common_step > last_common_step:
            raise ValueError(
                f"Finalist runs for {algorithm} have no common step range"
            )
        common_steps = (
            np.asarray([first_common_step])
            if first_common_step == last_common_step
            else np.linspace(first_common_step, last_common_step, num=200)
        )
        seed_curves = np.stack(
            [
                np.interp(common_steps, steps, returns)
                for steps, returns in curves
            ]
        )
        mean_curve = seed_curves.mean(axis=0)
        spread = (
            seed_curves.std(axis=0, ddof=1)
            if seed_curves.shape[0] > 1
            else np.zeros_like(mean_curve)
        )
        color, fill_color = colors[algorithm]
        label = "Dueling DQN" if algorithm == "dueling" else "DQN"

        for (steps, returns), run in zip(curves, finalist_runs):
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=returns,
                    mode="lines",
                    line={"color": color, "width": 1},
                    opacity=0.25,
                    name=f"{label}, seed {run['seed']}",
                    showlegend=False,
                    hovertemplate=(
                        f"{label}, seed {run['seed']}<br>"
                        "Paso %{x:.0f}<br>Media móvil %{y:.2f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

        fig.add_trace(
            go.Scatter(
                x=common_steps,
                y=mean_curve + spread,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=common_steps,
                y=mean_curve - spread,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=fill_color,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=common_steps,
                y=mean_curve,
                mode="lines",
                line={"color": color, "width": 3},
                name=(
                    f"{label} (LR={summary['learning_rate']:g}, "
                    f"gamma={summary['gamma']:g})"
                ),
                hovertemplate=(
                    f"{label}<br>Paso %{{x:.0f}}<br>"
                    "Retorno móvil %{y:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    algorithms = list(finalists)
    means = [
        finalists[name]["mean_return_last_episodes"] for name in algorithms
    ]
    deviations = [
        finalists[name]["std_return_across_seeds"] or 0.0
        for name in algorithms
    ]
    labels = [
        (
            f"{'Dueling DQN' if name == 'dueling' else 'DQN'}<br>"
            f"LR={finalists[name]['learning_rate']:g}, "
            f"gamma={finalists[name]['gamma']:g}"
        )
        for name in algorithms
    ]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=means,
            marker_color=[colors[name][0] for name in algorithms],
            error_y={"type": "data", "array": deviations, "visible": True},
            text=[f"{value:.2f}" for value in means],
            textposition="outside",
            customdata=np.asarray(deviations).reshape(-1, 1),
            hovertemplate=(
                "%{x}<br>Media=%{y:.2f}<br>"
                "Desv. entre semillas=%{customdata[0]:.2f}<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.update_xaxes(title_text="Pasos de interacción", row=1, col=1)
    fig.update_yaxes(title_text="Retorno (media móvil, 10 episodios)", row=1, col=1)
    fig.update_yaxes(title_text="Retorno medio", row=2, col=1)
    fig.update_layout(
        title="Comparación de las mejores configuraciones del barrido",
        height=950,
        width=1250,
        hovermode="x unified",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)
    return finalists


def _summarize_runs(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["algorithm"], row["learning_rate"], row["gamma"])].append(row)

    grouped_rows = []
    for (algorithm, learning_rate, gamma), rows in grouped.items():
        returns = [row["mean_return_last_episodes"] for row in rows]
        durations = [row["duration_seconds"] for row in rows]
        grouped_rows.append(
            {
                "algorithm": algorithm,
                "learning_rate": learning_rate,
                "gamma": gamma,
                "seeds": ";".join(str(row["seed"]) for row in rows),
                "n_seeds": len(rows),
                "mean_return_last_episodes": statistics.mean(returns),
                "std_return_across_seeds": (
                    statistics.stdev(returns) if len(returns) > 1 else ""
                ),
                "mean_duration_seconds": statistics.mean(durations),
            }
        )
    return grouped_rows


def write_sweep_reports(
    sweep_dir: Path,
    config: dict[str, Any],
    run_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped_rows = _summarize_runs(run_rows)
    summary_csv = sweep_dir / "sweep_summary.csv"
    summary_fields = [
        "algorithm",
        "learning_rate",
        "gamma",
        "seeds",
        "n_seeds",
        "mean_return_last_episodes",
        "std_return_across_seeds",
        "mean_duration_seconds",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(grouped_rows)

    heatmap_path = sweep_dir / "sweep_heatmap.html"
    create_heatmap(
        grouped_rows,
        config["algorithms"],
        config["grid"]["learning_rate"],
        config["grid"]["gamma"],
        heatmap_path,
    )
    comparison_path = sweep_dir / "sweep_comparison.html"
    finalists = create_finalist_comparison(grouped_rows, run_rows, comparison_path)
    print(f"\nPer-seed results: {sweep_dir / 'sweep_runs.csv'}")
    print(f"Aggregated results: {summary_csv}")
    print(f"Heatmap: {heatmap_path}")
    print(f"Finalist comparison: {comparison_path}")
    for algorithm, row in finalists.items():
        print(
            f"Best {algorithm}: learning_rate={row['learning_rate']:g}, "
            f"gamma={row['gamma']:g}, "
            f"mean return={row['mean_return_last_episodes']:.2f}, "
            f"std across seeds={row['std_return_across_seeds'] or 0.0:.2f}"
        )
    return finalists


def regenerate_sweep_reports(sweep_dir: Path) -> None:
    sweep_dir = sweep_dir.resolve()
    config_path = sweep_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing saved sweep config: {config_path}")
    config = load_config(config_path)
    run_rows = read_completed_runs(sweep_dir / "sweep_runs.csv", config)
    total_runs = (
        len(config["algorithms"])
        * len(expand_grid(config["grid"]))
        * len(config["seeds"])
    )
    if len(run_rows) != total_runs:
        raise ValueError(
            f"Cannot generate final reports: {len(run_rows)}/{total_runs} "
            "sweep runs are complete"
        )
    write_sweep_reports(sweep_dir, config, run_rows)


def run_sweep(
    config: dict[str, Any],
    output_root: Path | None = None,
    resume_dir: Path | None = None,
) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    if resume_dir is not None:
        if output_root is not None:
            raise ValueError("--output-dir cannot be used together with --resume")
        sweep_dir = resume_dir.resolve()
        saved_config_path = sweep_dir / "config.yaml"
        if not saved_config_path.is_file():
            raise FileNotFoundError(f"Missing saved sweep config: {saved_config_path}")
        if load_config(saved_config_path) != config:
            raise ValueError(
                "The supplied sweep config differs from the config saved in "
                f"{sweep_dir}"
            )
        runs_dir = sweep_dir / "runs"
        if not runs_dir.is_dir():
            raise FileNotFoundError(f"Missing sweep runs directory: {runs_dir}")
    else:
        output_root = output_root or (project_root / config["output_dir"])
        sweep_id = datetime.now().astimezone().strftime("sweep_%Y%m%d_%H%M%S_%f")
        sweep_dir = output_root / sweep_id
        runs_dir = sweep_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=False)
        with (sweep_dir / "config.yaml").open("w", encoding="utf-8") as config_file:
            yaml.safe_dump(config, config_file, sort_keys=False)

    combinations = expand_grid(config["grid"])
    total_runs = len(config["algorithms"]) * len(combinations) * len(config["seeds"])
    total_steps = total_runs * config["steps"]
    runs_csv = sweep_dir / "sweep_runs.csv"
    summary_rows = (
        read_completed_runs(runs_csv, config) if resume_dir is not None else []
    )
    completed_keys = {
        (row["algorithm"], row["learning_rate"], row["gamma"], row["seed"])
        for row in summary_rows
    }
    remaining_runs = total_runs - len(completed_keys)
    if resume_dir is None:
        print(
            f"Starting {total_runs} runs: {len(config['algorithms'])} algorithms, "
            f"{len(combinations)} hyperparameter combinations, "
            f"{len(config['seeds'])} seeds, {config['steps']} steps each "
            f"({total_steps:,} interaction steps total)."
        )
    else:
        print(
            f"Resuming {sweep_dir}: {len(completed_keys)}/{total_runs} runs "
            f"already complete; {remaining_runs} runs and "
            f"{remaining_runs * config['steps']:,} interaction steps remain."
        )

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
    file_mode = "a" if resume_dir is not None else "w"
    with runs_csv.open(file_mode, newline="", encoding="utf-8") as runs_file:
        writer = csv.DictWriter(runs_file, fieldnames=run_fields)
        if resume_dir is None:
            writer.writeheader()
        elif runs_csv.stat().st_size == 0:
            writer.writeheader()
        runs_file.flush()

        run_number = 0
        for algorithm in config["algorithms"]:
            for combination in combinations:
                for seed in config["seeds"]:
                    run_number += 1
                    key = (
                        algorithm,
                        float(combination["learning_rate"]),
                        float(combination["gamma"]),
                        seed,
                    )
                    if key in completed_keys:
                        continue
                    print(
                        f"\nRun {run_number}/{total_runs}: {algorithm}, "
                        f"learning_rate={combination['learning_rate']:g}, "
                        f"gamma={combination['gamma']:g}, seed={seed}"
                    )
                    args = argparse.Namespace(
                        algorithm=algorithm,
                        steps=config["steps"],
                        seed=seed,
                        **config["base"],
                        learning_rate=combination["learning_rate"],
                        gamma=combination["gamma"],
                        save_path=None,
                        log_dir=str(runs_dir),
                    )
                    result: TrainingResult = train(
                        args,
                        save_checkpoint=False,
                        generate_report=False,
                    )
                    episode_returns = result["episode_returns"]
                    if not episode_returns:
                        raise RuntimeError(
                            f"No complete episodes were recorded for {result['run_id']}"
                        )
                    selected_returns = episode_returns[
                        -config["selection_episodes"] :
                    ]
                    mean_return = statistics.mean(selected_returns)
                    row = {
                        "algorithm": algorithm,
                        "learning_rate": combination["learning_rate"],
                        "gamma": combination["gamma"],
                        "seed": seed,
                        "steps": config["steps"],
                        "episodes_completed": result["episodes_completed"],
                        "mean_return_last_episodes": mean_return,
                        "duration_seconds": result["duration_seconds"],
                        "run_id": result["run_id"],
                        "metrics_csv": to_portable_path(
                            Path(result["csv_path"]),
                            project_root,
                        ),
                        "metadata_json": to_portable_path(
                            Path(result["metadata_path"]),
                            project_root,
                        ),
                    }
                    writer.writerow(row)
                    runs_file.flush()
                    summary_rows.append(row)
                    completed_keys.add(key)

    write_sweep_reports(sweep_dir, config, summary_rows)
    return sweep_dir


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run a reproducible DQN/Dueling DQN hyperparameter sweep."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "sweep.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="root directory for this sweep's logs and reports",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume an interrupted sweep from its existing results directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the number of runs and steps without training",
    )
    parser.add_argument(
        "--report-only",
        type=Path,
        help="regenerate summary and charts from a completed sweep without training",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.report_only is not None:
        if args.resume is not None or args.output_dir is not None or args.dry_run:
            parser.error("--report-only cannot be combined with other run options")
        regenerate_sweep_reports(args.report_only)
        return
    if args.resume is not None and args.output_dir is not None:
        parser.error("--output-dir cannot be used together with --resume")

    combinations = expand_grid(config["grid"])
    total_runs = len(config["algorithms"]) * len(combinations) * len(config["seeds"])
    if args.dry_run:
        if args.resume is None:
            print(
                f"Configured sweep: {len(config['algorithms'])} algorithms × "
                f"{len(combinations)} combinations × {len(config['seeds'])} seeds "
                f"= {total_runs} runs; "
                f"{total_runs * config['steps']:,} total steps."
            )
        else:
            sweep_dir = args.resume.resolve()
            saved_config_path = sweep_dir / "config.yaml"
            if not saved_config_path.is_file():
                parser.error(f"Missing saved sweep config: {saved_config_path}")
            if load_config(saved_config_path) != config:
                parser.error(
                    "The supplied sweep config differs from the config saved in "
                    f"{sweep_dir}"
                )
            completed = read_completed_runs(
                sweep_dir / "sweep_runs.csv",
                config,
            )
            remaining = total_runs - len(completed)
            print(
                f"Resume preview for {sweep_dir}: {len(completed)}/{total_runs} "
                f"runs complete; {remaining} runs and "
                f"{remaining * config['steps']:,} steps remain."
            )
        return

    run_sweep(config, args.output_dir, resume_dir=args.resume)


if __name__ == "__main__":
    main()
