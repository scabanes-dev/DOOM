import argparse
import csv
import itertools
import json
import math
import shutil
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import yaml
from plotly.subplots import make_subplots

from scripts.evaluate import evaluate as evaluate_torch
from scripts.evaluate_rllib import evaluate as evaluate_rllib
from scripts.train import train as train_torch
from scripts.train_rllib import load_config as load_rllib_config
from scripts.train_rllib import train as train_rllib


ALGORITHMS = ("dqn", "dueling", "ppo", "rainbow")
FACTOR_NAMES = ("depth", "channel_multiplier", "geometry", "head_size")
L9_COLUMNS = (
    (0, 0, 0, 0),
    (0, 1, 1, 1),
    (0, 2, 2, 2),
    (1, 0, 1, 2),
    (1, 1, 2, 0),
    (1, 2, 0, 1),
    (2, 0, 2, 1),
    (2, 1, 0, 2),
    (2, 2, 1, 0),
)
RUN_FIELDS = (
    "algorithm",
    "architecture_id",
    "depth",
    "channel_multiplier",
    "geometry",
    "head_size",
    "conv_filters",
    "seed",
    "requested_steps",
    "evaluation_episodes",
    "evaluation_seed",
    "mean_eval_return",
    "std_eval_return",
    "training_duration_seconds",
    "evaluation_duration_seconds",
    "run_id",
    "run_dir",
)


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_sweep_config(
    config_path: Path,
    base_config_dir: Path | None = None,
) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file)
    if not isinstance(raw, dict):
        raise ValueError(f"Sweep config must be a YAML mapping: {config_path}")

    algorithm_settings = raw.get("algorithms")
    if not isinstance(algorithm_settings, dict) or set(algorithm_settings) != set(
        ALGORITHMS
    ):
        raise ValueError(f"algorithms must define exactly: {', '.join(ALGORITHMS)}")

    steps = raw.get("steps")
    if not _positive_int(steps):
        raise ValueError("steps must be a positive integer")
    seeds = raw.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique integers")

    evaluation_episodes = raw.get("evaluation_episodes")
    evaluation_seed = raw.get("evaluation_seed")
    if not _positive_int(evaluation_episodes):
        raise ValueError("evaluation_episodes must be a positive integer")
    if not isinstance(evaluation_seed, int) or isinstance(evaluation_seed, bool):
        raise ValueError("evaluation_seed must be an integer")

    output_dir = raw.get("output_dir", "results/cnn_sweeps")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a non-empty path string")

    architecture = raw.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("architecture must be a mapping")
    base_channels = architecture.get("base_channels")
    depths = architecture.get("depths")
    multipliers = architecture.get("channel_multipliers")
    geometries = architecture.get("geometry_profiles")
    head_sizes = architecture.get("head_sizes")
    rows = architecture.get("l9_rows")
    if (
        not isinstance(base_channels, list)
        or len(base_channels) < 4
        or any(not _positive_int(value) for value in base_channels)
    ):
        raise ValueError("architecture.base_channels must contain 4 positive integers")
    if (
        not isinstance(depths, list)
        or len(depths) != 3
        or any(not _positive_int(value) for value in depths)
        or len(set(depths)) != 3
    ):
        raise ValueError("architecture.depths must contain 3 unique positive integers")
    if (
        not isinstance(multipliers, list)
        or len(multipliers) != 3
        or any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
            for value in multipliers
        )
        or len(set(multipliers)) != 3
    ):
        raise ValueError(
            "architecture.channel_multipliers must contain 3 unique positive numbers"
        )
    if (
        not isinstance(geometries, dict)
        or len(geometries) != 3
        or any(
            not isinstance(name, str)
            or not name
            or not isinstance(profile, list)
            or len(profile) < max(depths)
            or any(
                not isinstance(layer, list)
                or len(layer) != 2
                or any(not _positive_int(value) for value in layer)
                for layer in profile
            )
            for name, profile in geometries.items()
        )
    ):
        raise ValueError(
            "architecture.geometry_profiles must define 3 profiles with "
            "[kernel, stride] pairs for every layer"
        )
    if (
        not isinstance(head_sizes, list)
        or len(head_sizes) != 3
        or any(not _positive_int(value) for value in head_sizes)
        or len(set(head_sizes)) != 3
    ):
        raise ValueError("architecture.head_sizes must contain 3 unique positive integers")
    if (
        not isinstance(rows, list)
        or len(rows) != 9
        or any(
            not isinstance(row, list)
            or len(row) != 4
            or any(not isinstance(value, int) or value not in (0, 1, 2) for value in row)
            for row in rows
        )
    ):
        raise ValueError("architecture.l9_rows must define 9 rows of four level indexes")
    for left, right in itertools.combinations(range(4), 2):
        pairs = {(row[left], row[right]) for row in rows}
        if len(pairs) != 9:
            raise ValueError("architecture.l9_rows must balance every factor pair")

    config_dir = base_config_dir or config_path.parent
    normalized_algorithms: dict[str, Any] = {}
    for name in ("dqn", "dueling"):
        settings = algorithm_settings[name]
        training = settings.get("training") if isinstance(settings, dict) else None
        required = {
            "buffer_size",
            "batch_size",
            "learning_starts",
            "target_update_freq",
            "epsilon_decay_steps",
            "min_epsilon",
            "learning_rate",
            "gamma",
        }
        if not isinstance(training, dict) or set(training) != required:
            raise ValueError(
                f"algorithms.{name}.training must define exactly "
                f"{', '.join(sorted(required))}"
            )
        if any(not _positive_int(training[key]) for key in required - {"min_epsilon", "gamma", "learning_rate"}):
            raise ValueError(f"algorithms.{name}.training integer settings must be positive")
        if training["buffer_size"] < training["batch_size"]:
            raise ValueError(f"algorithms.{name}.training buffer_size must cover batch_size")
        if training["learning_starts"] < training["batch_size"]:
            raise ValueError(f"algorithms.{name}.training learning_starts must cover batch_size")
        if (
            not isinstance(training["learning_rate"], (int, float))
            or training["learning_rate"] <= 0
            or not isinstance(training["gamma"], (int, float))
            or not 0 <= training["gamma"] <= 1
            or not isinstance(training["min_epsilon"], (int, float))
            or not 0 <= training["min_epsilon"] <= 1
        ):
            raise ValueError(f"algorithms.{name}.training has invalid float settings")
        normalized_algorithms[name] = {"training": training}

    for name in ("ppo", "rainbow"):
        settings = algorithm_settings[name]
        base_name = settings.get("base_config") if isinstance(settings, dict) else None
        if not isinstance(base_name, str) or not base_name:
            raise ValueError(f"algorithms.{name}.base_config must be a YAML filename")
        base_path = config_dir / base_name
        base_config = load_rllib_config(base_path, name)
        normalized_algorithms[name] = {
            "base_config": base_config,
            "base_config_path": base_path,
        }

    normalized = {
        **raw,
        "algorithms": normalized_algorithms,
        "steps": steps,
        "seeds": seeds,
        "evaluation_episodes": evaluation_episodes,
        "evaluation_seed": evaluation_seed,
        "output_dir": output_dir,
        "source_config_path": config_path.resolve(),
    }
    candidates = expand_architectures(normalized)
    for candidate in candidates:
        _validate_spatial_dimensions(candidate["conv_filters"])
    return normalized


def expand_architectures(config: dict[str, Any]) -> list[dict[str, Any]]:
    settings = config["architecture"]
    levels = (
        settings["depths"],
        settings["channel_multipliers"],
        list(settings["geometry_profiles"]),
        settings["head_sizes"],
    )
    candidates = []
    for index, row in enumerate(settings["l9_rows"], start=1):
        depth, multiplier, geometry_name, head_size = (
            levels[column][level] for column, level in enumerate(row)
        )
        profile = settings["geometry_profiles"][geometry_name]
        channels = [
            max(1, int(round(base * multiplier)))
            for base in settings["base_channels"][:depth]
        ]
        conv_filters = [
            [channels[layer], *profile[layer]]
            for layer in range(depth)
        ]
        candidates.append(
            {
                "architecture_id": f"cnn_{index:02d}",
                "depth": depth,
                "channel_multiplier": float(multiplier),
                "geometry": geometry_name,
                "head_size": head_size,
                "conv_filters": conv_filters,
            }
        )
    return candidates


def _validate_spatial_dimensions(conv_filters: list[list[int]]) -> tuple[int, int]:
    height = width = 84
    for _, kernel, stride in conv_filters:
        height = (height - kernel) // stride + 1
        width = (width - kernel) // stride + 1
        if height < 1 or width < 1:
            raise ValueError("A CNN candidate collapses the 84x84 observation")
    return height, width


def _row_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (row["algorithm"], row["architecture_id"], int(row["seed"]))


def _read_completed_runs(path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing completed run CSV: {path}")
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not set(RUN_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"Invalid CNN sweep results CSV: {path}")
        source_rows = list(reader)

    expected = {
        (algorithm, candidate["architecture_id"], seed)
        for algorithm in ALGORITHMS
        for candidate in expand_architectures(config)
        for seed in config["seeds"]
    }
    seen = set()
    parsed = []
    for row in source_rows:
        key = _row_key(row)
        if key not in expected:
            raise ValueError(f"Existing run is not in this sweep config: {key}")
        if key in seen:
            raise ValueError(f"Duplicate completed run: {key}")
        if int(row["requested_steps"]) != config["steps"]:
            raise ValueError(f"Existing run {key} has a different step budget")
        if int(row["evaluation_episodes"]) != config["evaluation_episodes"]:
            raise ValueError(f"Existing run {key} has a different evaluation budget")
        seen.add(key)
        parsed.append(
            {
                **row,
                "depth": int(row["depth"]),
                "channel_multiplier": float(row["channel_multiplier"]),
                "head_size": int(row["head_size"]),
                "seed": int(row["seed"]),
                "requested_steps": int(row["requested_steps"]),
                "evaluation_episodes": int(row["evaluation_episodes"]),
                "evaluation_seed": int(row["evaluation_seed"]),
                "mean_eval_return": float(row["mean_eval_return"]),
                "std_eval_return": float(row["std_eval_return"]),
                "training_duration_seconds": float(row["training_duration_seconds"]),
                "evaluation_duration_seconds": float(row["evaluation_duration_seconds"]),
                "conv_filters": json.loads(row["conv_filters"]),
            }
        )
    return parsed


def _summarize_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["algorithm"], row["architecture_id"])].append(row)

    summaries = []
    for (algorithm, architecture_id), candidate_rows in grouped.items():
        candidate = {
            key: candidate_rows[0][key]
            for key in (
                "architecture_id",
                "depth",
                "channel_multiplier",
                "geometry",
                "head_size",
                "conv_filters",
            )
        }
        returns = [row["mean_eval_return"] for row in candidate_rows]
        summaries.append(
            {
                "algorithm": algorithm,
                **candidate,
                "n_seeds": len(returns),
                "mean_eval_return": statistics.mean(returns),
                "std_eval_return_across_seeds": (
                    statistics.stdev(returns) if len(returns) > 1 else 0.0
                ),
                "mean_episode_std": statistics.mean(
                    row["std_eval_return"] for row in candidate_rows
                ),
                "mean_training_duration_seconds": statistics.mean(
                    row["training_duration_seconds"] for row in candidate_rows
                ),
            }
        )
    return summaries


def _write_heatmap(
    algorithm: str,
    summaries: list[dict[str, Any]],
    output_path: Path,
) -> None:
    rows = [row for row in summaries if row["algorithm"] == algorithm]
    if not rows:
        raise ValueError(f"No sweep summary rows for {algorithm}")
    factor_levels = {
        "depth": sorted({row["depth"] for row in rows}),
        "channel_multiplier": sorted({row["channel_multiplier"] for row in rows}),
        "geometry": list(dict.fromkeys(row["geometry"] for row in rows)),
        "head_size": sorted({row["head_size"] for row in rows}),
    }
    all_scores = [row["mean_eval_return"] for row in rows]
    color_min = min(all_scores)
    color_max = max(all_scores)
    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=[
            f"{left} × {right}"
            for left, right in itertools.combinations(FACTOR_NAMES, 2)
        ],
    )
    summary_by_factors = {
        (
            row["depth"],
            row["channel_multiplier"],
            row["geometry"],
            row["head_size"],
        ): row
        for row in rows
    }

    for panel, (x_factor, y_factor) in enumerate(
        itertools.combinations(FACTOR_NAMES, 2),
        start=1,
    ):
        x_values = factor_levels[x_factor]
        y_values = factor_levels[y_factor]
        z_values = []
        hover_text = []
        for y_value in y_values:
            z_row = []
            text_row = []
            for x_value in x_values:
                matching = [
                    row
                    for row in rows
                    if row[x_factor] == x_value and row[y_factor] == y_value
                ]
                if len(matching) != 1:
                    raise ValueError(
                        f"Expected one L9 candidate for {algorithm}: "
                        f"{x_factor}={x_value}, {y_factor}={y_value}"
                    )
                match = matching[0]
                z_row.append(match["mean_eval_return"])
                remaining = [
                    name for name in FACTOR_NAMES if name not in (x_factor, y_factor)
                ]
                details = "<br>".join(
                    f"{name}={match[name]}" for name in remaining
                )
                text_row.append(
                    f"{match['architecture_id']}<br>{details}"
                    f"<br>SD across seeds={match['std_eval_return_across_seeds']:.2f}"
                )
            z_values.append(z_row)
            hover_text.append(text_row)

        row_index = (panel - 1) // 3 + 1
        column_index = (panel - 1) % 3 + 1
        fig.add_trace(
            go.Heatmap(
                x=[str(value) for value in x_values],
                y=[str(value) for value in y_values],
                z=z_values,
                text=hover_text,
                coloraxis="coloraxis",
                hovertemplate=(
                    f"{x_factor}=%{{x}}<br>{y_factor}=%{{y}}"
                    "<br>mean greedy return=%{z:.2f}<br>%{text}<extra></extra>"
                ),
            ),
            row=row_index,
            col=column_index,
        )
        fig.update_xaxes(title_text=x_factor, row=row_index, col=column_index)
        fig.update_yaxes(title_text=y_factor, row=row_index, col=column_index)

    fig.update_layout(
        title=f"{algorithm.upper()} CNN architecture sweep (greedy evaluation)",
        coloraxis={
            "cmin": color_min,
            "cmax": color_max,
            "colorbar": {"title": "Mean return"},
        },
        height=850,
        width=1500,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)


def write_sweep_reports(
    sweep_dir: Path,
    rows: list[dict[str, Any]],
) -> None:
    summaries = _summarize_runs(rows)
    summary_path = sweep_dir / "sweep_summary.csv"
    fields = [
        "algorithm",
        "architecture_id",
        "depth",
        "channel_multiplier",
        "geometry",
        "head_size",
        "conv_filters",
        "n_seeds",
        "mean_eval_return",
        "std_eval_return_across_seeds",
        "mean_episode_std",
        "mean_training_duration_seconds",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    **row,
                    "conv_filters": json.dumps(row["conv_filters"]),
                }
            )
    for algorithm in ALGORITHMS:
        _write_heatmap(
            algorithm,
            summaries,
            sweep_dir / f"heatmap_{algorithm}.html",
        )
    print(f"\nPer-seed results: {sweep_dir / 'sweep_runs.csv'}")
    print(f"Aggregated results: {summary_path}")
    for algorithm in ALGORITHMS:
        heatmap_path = sweep_dir / f"heatmap_{algorithm}.html"
        best = max(
            (row for row in summaries if row["algorithm"] == algorithm),
            key=lambda row: row["mean_eval_return"],
        )
        print(
            f"{algorithm.upper()} heatmap: {heatmap_path}; "
            f"best={best['architecture_id']} "
            f"mean={best['mean_eval_return']:.2f} "
            f"SD across seeds={best['std_eval_return_across_seeds']:.2f}"
        )


def _save_snapshot(config_path: Path, config: dict[str, Any], sweep_dir: Path) -> None:
    shutil.copyfile(config_path, sweep_dir / "sweep_config.yaml")
    base_dir = sweep_dir / "base_configs"
    base_dir.mkdir()
    for algorithm in ("ppo", "rainbow"):
        settings = config["algorithms"][algorithm]
        shutil.copyfile(
            settings["base_config_path"],
            base_dir / settings["base_config_path"].name,
        )


def _run_one(
    algorithm: str,
    candidate: dict[str, Any],
    seed: int,
    config: dict[str, Any],
    sweep_dir: Path,
) -> dict[str, Any]:
    run_root = sweep_dir / "runs" / algorithm
    run_root.mkdir(parents=True, exist_ok=True)
    architecture = {
        "conv_filters": candidate["conv_filters"],
        "head_size": candidate["head_size"],
    }
    if algorithm in ("dqn", "dueling"):
        settings = config["algorithms"][algorithm]["training"]
        checkpoint_path = (
            sweep_dir
            / "checkpoints"
            / f"{algorithm}_{candidate['architecture_id']}_seed{seed}.pt"
        )
        args = argparse.Namespace(
            algorithm=algorithm,
            steps=config["steps"],
            seed=seed,
            **settings,
            save_path=str(checkpoint_path),
            log_dir=str(run_root),
        )
        training_result = train_torch(
            args,
            architecture=architecture,
            save_checkpoint=True,
            generate_report=False,
        )
        run_dir = Path(training_result["metadata_path"]).parent
        checkpoint = checkpoint_path
        run_id = training_result["run_id"]
        training_duration = training_result["duration_seconds"]
        evaluation_path = run_dir / "greedy_evaluation.csv"
        evaluation_start = time.perf_counter()
        evaluation = evaluate_torch(
            config["evaluation_episodes"],
            config["evaluation_seed"],
            False,
            checkpoint,
        )
    else:
        settings = config["algorithms"][algorithm]["base_config"]
        training_config = {
            **settings,
            "steps": config["steps"],
            "seed": seed,
            "model": {
                **settings["model"],
                "conv_filters": candidate["conv_filters"],
                "head_fcnet_hiddens": [candidate["head_size"]],
            },
        }
        run_dir = train_rllib(
            algorithm,
            training_config,
            config["steps"],
            seed,
            run_root,
            save_checkpoint=True,
        )
        checkpoint = run_dir / "checkpoint"
        with (run_dir / "metadata.json").open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        run_id = metadata["run_id"]
        training_duration = metadata["duration_seconds"]
        evaluation_path = run_dir / "greedy_evaluation.csv"
        evaluation_start = time.perf_counter()
        evaluation = evaluate_rllib(
            checkpoint,
            config["evaluation_episodes"],
            config["evaluation_seed"],
            False,
            0.0,
            evaluation_path,
        )

    evaluation_duration = time.perf_counter() - evaluation_start
    if isinstance(evaluation, dict):
        mean_return = float(evaluation["mean_return"])
        std_return = float(evaluation["std_return"])
        episode_returns = evaluation.get("episode_returns")
    else:
        raise RuntimeError(f"Greedy evaluation returned no summary for {run_id}")
    if not math.isfinite(mean_return) or not math.isfinite(std_return):
        raise RuntimeError(f"Greedy evaluation returned non-finite scores for {run_id}")
    if episode_returns is not None:
        with evaluation_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=("episode", "seed", "episode_return"),
            )
            writer.writeheader()
            writer.writerows(
                {
                    "episode": index + 1,
                    "seed": config["evaluation_seed"] + index,
                    "episode_return": score,
                }
                for index, score in enumerate(episode_returns)
            )

    return {
        "algorithm": algorithm,
        **candidate,
        "seed": seed,
        "requested_steps": config["steps"],
        "evaluation_episodes": config["evaluation_episodes"],
        "evaluation_seed": config["evaluation_seed"],
        "mean_eval_return": mean_return,
        "std_eval_return": std_return,
        "training_duration_seconds": training_duration,
        "evaluation_duration_seconds": evaluation_duration,
        "run_id": run_id,
        "run_dir": str(run_dir.resolve()),
    }


def run_sweep(
    config: dict[str, Any],
    sweep_dir: Path,
    *,
    resume: bool = False,
) -> Path:
    if resume:
        sweep_dir = sweep_dir.resolve()
        if not (sweep_dir / "runs").is_dir():
            raise FileNotFoundError(f"Missing runs directory in {sweep_dir}")
        rows = _read_completed_runs(sweep_dir / "sweep_runs.csv", config)
    else:
        sweep_dir.mkdir(parents=True, exist_ok=False)
        (sweep_dir / "runs").mkdir()
        (sweep_dir / "checkpoints").mkdir()
        _save_snapshot(config["source_config_path"], config, sweep_dir)
        rows = []

    candidates = expand_architectures(config)
    completed = {_row_key(row) for row in rows}
    total_runs = len(ALGORITHMS) * len(candidates) * len(config["seeds"])
    remaining = total_runs - len(completed)
    print(
        f"{'Resuming' if resume else 'Starting'} {sweep_dir}: "
        f"{len(completed)}/{total_runs} runs complete; "
        f"{remaining} training runs and "
        f"{remaining * config['evaluation_episodes']} greedy evaluation episodes remain."
    )

    runs_path = sweep_dir / "sweep_runs.csv"
    mode = "a" if resume else "w"
    if remaining:
        try:
            import ray
        except ImportError as exc:
            raise RuntimeError(
                "Ray RLlib is required for the four-model sweep. Use the "
                "separate environment described in requirements-rllib.txt."
            ) from exc

        ray_started_here = not ray.is_initialized()
        if ray_started_here:
            ray.init(
                include_dashboard=False,
                ignore_reinit_error=True,
                num_cpus=2,
                num_gpus=1,
            )
        try:
            with runs_path.open(mode, newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=RUN_FIELDS)
                if not resume:
                    writer.writeheader()
                    output_file.flush()

                for algorithm in ALGORITHMS:
                    for candidate in candidates:
                        for seed in config["seeds"]:
                            key = (algorithm, candidate["architecture_id"], seed)
                            if key in completed:
                                continue
                            print(
                                f"\nRun {len(completed) + 1}/{total_runs}: "
                                f"{algorithm}, {candidate['architecture_id']}, "
                                f"seed={seed}, filters={candidate['conv_filters']}, "
                                f"head={candidate['head_size']}"
                            )
                            row = _run_one(
                                algorithm,
                                candidate,
                                seed,
                                config,
                                sweep_dir,
                            )
                            writer.writerow(
                                {
                                    **row,
                                    "conv_filters": json.dumps(row["conv_filters"]),
                                }
                            )
                            output_file.flush()
                            rows.append(row)
                            completed.add(key)
        finally:
            if ray_started_here:
                ray.shutdown()

    if len(rows) != total_runs:
        raise RuntimeError(
            f"Sweep ended with {len(rows)}/{total_runs} completed runs"
        )
    write_sweep_reports(sweep_dir, rows)
    return sweep_dir


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Sweep CNN depth, channel width, convolution geometry, and dense head "
            "for DQN, Dueling, PPO, and Rainbow."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "cnn_architecture_sweep.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the architecture set and report the run budget without training",
    )
    args = parser.parse_args()
    if args.resume is not None and args.output_dir is not None:
        parser.error("--output-dir cannot be used with --resume")

    if args.resume is not None:
        sweep_dir = args.resume.resolve()
        saved_config = sweep_dir / "sweep_config.yaml"
        if not saved_config.is_file():
            parser.error(f"Missing saved sweep config: {saved_config}")
        config = load_sweep_config(saved_config, sweep_dir / "base_configs")
    else:
        config_path = args.config.resolve()
        config = load_sweep_config(config_path)
        output_root = args.output_dir or project_root / config["output_dir"]
        sweep_id = datetime.now().astimezone().strftime(
            "cnn_architecture_sweep_%Y%m%d_%H%M%S_%f"
        )
        sweep_dir = output_root.resolve() / sweep_id

    candidates = expand_architectures(config)
    total_runs = len(ALGORITHMS) * len(candidates) * len(config["seeds"])
    total_steps = total_runs * config["steps"]
    if args.dry_run:
        completed_count = 0
        if args.resume is not None:
            completed_count = len(
                _read_completed_runs(sweep_dir / "sweep_runs.csv", config)
            )
        remaining = total_runs - completed_count
        print(
            f"{completed_count}/{total_runs} runs complete; "
            f"{remaining} training runs, {remaining * config['steps']:,} "
            f"training steps, and "
            f"{remaining * config['evaluation_episodes']} greedy evaluation episodes "
            f"remain. {len(candidates)} architectures per model; "
            f"{total_steps:,} total steps for a new sweep."
        )
        for candidate in candidates:
            print(
                f"{candidate['architecture_id']}: depth={candidate['depth']}, "
                f"width={candidate['channel_multiplier']:g}x, "
                f"geometry={candidate['geometry']}, head={candidate['head_size']}, "
                f"filters={candidate['conv_filters']}"
            )
        return
    run_sweep(config, sweep_dir, resume=args.resume is not None)


if __name__ == "__main__":
    main()
