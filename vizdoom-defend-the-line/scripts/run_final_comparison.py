import argparse
import csv
import json
import math
import shutil
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import yaml

from scripts.evaluate import evaluate as evaluate_torch
from scripts.evaluate_rllib import evaluate as evaluate_rllib
from scripts.train import train as train_torch
from scripts.train_rllib import load_config as load_rllib_config
from scripts.train_rllib import train as train_rllib
from src.utils import resolve_stored_path, to_portable_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


ALGORITHMS = ("dqn", "dueling", "ppo", "rainbow")
BASELINE_NAME = "random"
RUN_FIELDS = (
    "algorithm",
    "seed",
    "steps",
    "evaluation_episodes",
    "evaluation_seed",
    "mean_eval_return",
    "std_eval_return",
    "training_duration_seconds",
    "evaluation_duration_seconds",
    "learning_rate",
    "gamma",
    "architecture",
    "run_id",
    "run_dir",
    "evaluation_csv",
)


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def load_config(
    config_path: Path,
    base_config_dir: Path | None = None,
) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file)
    if not isinstance(raw, dict):
        raise ValueError(f"Comparison config must be a YAML mapping: {config_path}")

    steps = raw.get("steps")
    seeds = raw.get("seeds")
    evaluation_episodes = raw.get("evaluation_episodes")
    evaluation_seed = raw.get("evaluation_seed")
    if not _positive_int(steps):
        raise ValueError("steps must be a positive integer")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if not _positive_int(evaluation_episodes):
        raise ValueError("evaluation_episodes must be a positive integer")
    if not isinstance(evaluation_seed, int) or isinstance(evaluation_seed, bool):
        raise ValueError("evaluation_seed must be an integer")
    output_dir = raw.get("output_dir")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a non-empty path string")

    model_settings = raw.get("models")
    if not isinstance(model_settings, dict) or set(model_settings) != set(ALGORITHMS):
        raise ValueError(f"models must define exactly: {', '.join(ALGORITHMS)}")

    base_dir = base_config_dir or config_path.parent
    models: dict[str, Any] = {}
    for algorithm, settings in model_settings.items():
        if not isinstance(settings, dict):
            raise ValueError(f"models.{algorithm} must be a mapping")
        model_type = settings.get("type")
        architecture = settings.get("architecture")
        if model_type not in ("torch", "rllib"):
            raise ValueError(f"models.{algorithm}.type must be torch or rllib")
        if not isinstance(architecture, dict):
            raise ValueError(f"models.{algorithm}.architecture must be a mapping")
        conv_filters = architecture.get("conv_filters")
        head_size = architecture.get("head_size")
        if (
            not isinstance(conv_filters, list)
            or not conv_filters
            or any(
                not isinstance(layer, list)
                or len(layer) != 3
                or any(not _positive_int(value) for value in layer)
                for layer in conv_filters
            )
        ):
            raise ValueError(
                f"models.{algorithm}.architecture.conv_filters must contain "
                "[channels, kernel, stride] positive integer triples"
            )
        if not _positive_int(head_size):
            raise ValueError(f"models.{algorithm}.architecture.head_size must be positive")

        normalized = {
            "type": model_type,
            "architecture": architecture,
        }
        if model_type == "torch":
            training = settings.get("training")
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
                    f"models.{algorithm}.training must define exactly "
                    f"{', '.join(sorted(required))}"
                )
            for name in required - {"min_epsilon", "learning_rate", "gamma"}:
                if not _positive_int(training[name]):
                    raise ValueError(
                        f"models.{algorithm}.training.{name} must be positive"
                    )
            if training["buffer_size"] < training["batch_size"]:
                raise ValueError(f"models.{algorithm} buffer_size must cover batch_size")
            if training["learning_starts"] < training["batch_size"]:
                raise ValueError(
                    f"models.{algorithm} learning_starts must cover batch_size"
                )
            if (
                not isinstance(training["learning_rate"], (int, float))
                or isinstance(training["learning_rate"], bool)
                or training["learning_rate"] <= 0
                or not isinstance(training["gamma"], (int, float))
                or isinstance(training["gamma"], bool)
                or not 0 <= training["gamma"] <= 1
                or not isinstance(training["min_epsilon"], (int, float))
                or isinstance(training["min_epsilon"], bool)
                or not 0 <= training["min_epsilon"] <= 1
            ):
                raise ValueError(f"models.{algorithm}.training has invalid values")
            normalized["training"] = training
        else:
            base_config_name = settings.get("base_config")
            overrides = settings.get("training_overrides")
            if not isinstance(base_config_name, str) or not base_config_name:
                raise ValueError(f"models.{algorithm}.base_config must be a filename")
            if not isinstance(overrides, dict) or set(overrides) != {
                "learning_rate",
                "gamma",
            }:
                raise ValueError(
                    f"models.{algorithm}.training_overrides must define "
                    "learning_rate and gamma"
                )
            if (
                not isinstance(overrides["learning_rate"], (int, float))
                or overrides["learning_rate"] <= 0
                or not isinstance(overrides["gamma"], (int, float))
                or not 0 <= overrides["gamma"] <= 1
            ):
                raise ValueError(f"models.{algorithm}.training_overrides are invalid")
            base_path = base_dir / base_config_name
            base_config = load_rllib_config(base_path, algorithm)
            normalized.update(
                {
                    "base_config": base_config,
                    "base_config_path": base_path,
                    "training_overrides": overrides,
                }
            )
        models[algorithm] = normalized

    return {
        "steps": steps,
        "seeds": seeds,
        "evaluation_episodes": evaluation_episodes,
        "evaluation_seed": evaluation_seed,
        "output_dir": output_dir,
        "models": models,
        "source_config_path": config_path.resolve(),
    }


def _expected_keys(config: dict[str, Any]) -> set[tuple[str, int]]:
    return {
        (algorithm, seed)
        for algorithm in ALGORITHMS
        for seed in config["seeds"]
    }


def _read_completed(path: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing comparison results CSV: {path}")
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None or not set(RUN_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"Invalid comparison results CSV: {path}")
        source_rows = list(reader)

    expected = _expected_keys(config)
    seen: set[tuple[str, int]] = set()
    rows = []
    for row in source_rows:
        key = (row["algorithm"], int(row["seed"]))
        if key not in expected:
            raise ValueError(f"Unexpected comparison run in results CSV: {key}")
        if key in seen:
            raise ValueError(f"Duplicate comparison run in results CSV: {key}")
        if int(row["steps"]) != config["steps"]:
            raise ValueError(f"Comparison run {key} has a different step budget")
        if int(row["evaluation_episodes"]) != config["evaluation_episodes"]:
            raise ValueError(f"Comparison run {key} has a different evaluation budget")
        if int(row["evaluation_seed"]) != config["evaluation_seed"]:
            raise ValueError(f"Comparison run {key} has a different evaluation seed")
        seen.add(key)
        rows.append(
            {
                **row,
                "seed": key[1],
                "steps": int(row["steps"]),
                "evaluation_episodes": int(row["evaluation_episodes"]),
                "evaluation_seed": int(row["evaluation_seed"]),
                "mean_eval_return": float(row["mean_eval_return"]),
                "std_eval_return": float(row["std_eval_return"]),
                "learning_rate": float(row["learning_rate"]),
                "gamma": float(row["gamma"]),
                "architecture": json.loads(row["architecture"]),
                "training_duration_seconds": float(
                    row["training_duration_seconds"]
                ),
                "evaluation_duration_seconds": float(
                    row["evaluation_duration_seconds"]
                ),
            }
        )
    return rows


def _read_baseline(comparison_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    summary_path = comparison_dir / "random_baseline.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing random baseline summary: {summary_path}")
    with summary_path.open(encoding="utf-8") as summary_file:
        summary = json.load(summary_file)
    if (
        summary.get("episodes") != config["evaluation_episodes"]
        or summary.get("seed") != config["evaluation_seed"]
    ):
        raise ValueError("Saved random baseline does not match the comparison protocol")
    evaluation_path = resolve_stored_path(
        summary["evaluation_csv"],
        comparison_dir,
        PROJECT_ROOT,
    )
    if not evaluation_path.is_file():
        raise FileNotFoundError(f"Missing random baseline episodes: {evaluation_path}")
    return {
        "algorithm": BASELINE_NAME,
        "seed": config["evaluation_seed"],
        "evaluation_seed": config["evaluation_seed"],
        "evaluation_episodes": config["evaluation_episodes"],
        "mean_eval_return": float(summary["mean_return"]),
        "std_eval_return": float(summary["std_return"]),
        "evaluation_csv": str(evaluation_path.resolve()),
    }


def _run_baseline(
    config: dict[str, Any],
    comparison_dir: Path,
) -> dict[str, Any]:
    evaluation = evaluate_torch(
        config["evaluation_episodes"],
        config["evaluation_seed"],
        False,
    )
    episodes_path = comparison_dir / "random_baseline_episodes.csv"
    with episodes_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("episode", "seed", "episode_return"),
        )
        writer.writeheader()
        writer.writerows(
            {
                "episode": episode + 1,
                "seed": config["evaluation_seed"] + episode,
                "episode_return": score,
            }
            for episode, score in enumerate(evaluation["episode_returns"])
        )
    summary = {
        "algorithm": BASELINE_NAME,
        "episodes": config["evaluation_episodes"],
        "seed": config["evaluation_seed"],
        "mean_return": evaluation["mean_return"],
        "std_return": evaluation["std_return"],
        "evaluation_csv": to_portable_path(episodes_path, comparison_dir),
    }
    with (comparison_dir / "random_baseline.json").open(
        "w",
        encoding="utf-8",
    ) as summary_file:
        json.dump(summary, summary_file, indent=2)
    return _read_baseline(comparison_dir, config)


def _run_one(
    algorithm: str,
    seed: int,
    config: dict[str, Any],
    comparison_dir: Path,
) -> dict[str, Any]:
    settings = config["models"][algorithm]
    architecture = settings["architecture"]
    run_root = comparison_dir / "runs" / algorithm
    run_root.mkdir(parents=True, exist_ok=True)

    if settings["type"] == "torch":
        checkpoint_path = (
            comparison_dir / "checkpoints" / f"{algorithm}_seed{seed}.pt"
        )
        args = argparse.Namespace(
            algorithm=algorithm,
            steps=config["steps"],
            seed=seed,
            **settings["training"],
            save_path=str(checkpoint_path),
            log_dir=str(run_root),
        )
        result = train_torch(
            args,
            architecture=architecture,
            save_checkpoint=True,
            generate_report=False,
        )
        run_dir = Path(result["metadata_path"]).parent
        training_duration = result["duration_seconds"]
        run_id = result["run_id"]
        evaluation_path = run_dir / "greedy_evaluation.csv"
        evaluation_start = time.perf_counter()
        evaluation = evaluate_torch(
            config["evaluation_episodes"],
            config["evaluation_seed"],
            False,
            checkpoint_path,
        )
        evaluation_duration = time.perf_counter() - evaluation_start
        evaluation_returns = evaluation["episode_returns"]
        with evaluation_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=("episode", "seed", "episode_return"),
            )
            writer.writeheader()
            writer.writerows(
                {
                    "episode": episode + 1,
                    "seed": config["evaluation_seed"] + episode,
                    "episode_return": score,
                }
                for episode, score in enumerate(evaluation_returns)
            )
        mean_return = float(evaluation["mean_return"])
        std_return = float(evaluation["std_return"])
    else:
        base_config = settings["base_config"]
        training = {
            **base_config["training"],
            **settings["training_overrides"],
        }
        training_config = {
            **base_config,
            "steps": config["steps"],
            "seed": seed,
            "model": {
                **base_config["model"],
                "conv_filters": architecture["conv_filters"],
                "head_fcnet_hiddens": [architecture["head_size"]],
            },
            "training": training,
        }
        run_dir = train_rllib(
            algorithm,
            training_config,
            config["steps"],
            seed,
            run_root,
            save_checkpoint=True,
        )
        with (run_dir / "metadata.json").open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        training_duration = float(metadata["duration_seconds"])
        run_id = metadata["run_id"]
        evaluation_path = run_dir / "greedy_evaluation.csv"
        evaluation_start = time.perf_counter()
        evaluation = evaluate_rllib(
            run_dir / "checkpoint",
            config["evaluation_episodes"],
            config["evaluation_seed"],
            False,
            0.0,
            evaluation_path,
        )
        evaluation_duration = time.perf_counter() - evaluation_start
        mean_return = float(evaluation["mean_return"])
        std_return = float(evaluation["std_return"])

    if not math.isfinite(mean_return) or not math.isfinite(std_return):
        raise RuntimeError(f"Non-finite evaluation result for {algorithm}, seed {seed}")
    return {
        "algorithm": algorithm,
        "seed": seed,
        "steps": config["steps"],
        "evaluation_episodes": config["evaluation_episodes"],
        "evaluation_seed": config["evaluation_seed"],
        "mean_eval_return": mean_return,
        "std_eval_return": std_return,
        "training_duration_seconds": training_duration,
        "evaluation_duration_seconds": evaluation_duration,
        "learning_rate": (
            settings["training"]["learning_rate"]
            if settings["type"] == "torch"
            else settings["training_overrides"]["learning_rate"]
        ),
        "gamma": (
            settings["training"]["gamma"]
            if settings["type"] == "torch"
            else settings["training_overrides"]["gamma"]
        ),
        "architecture": architecture,
        "run_id": run_id,
        "run_dir": to_portable_path(run_dir, comparison_dir),
        "evaluation_csv": to_portable_path(evaluation_path, comparison_dir),
    }


def _summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for algorithm in ALGORITHMS:
        selected = [row for row in rows if row["algorithm"] == algorithm]
        if not selected:
            continue
        if len(selected) != len({row["seed"] for row in selected}):
            raise ValueError(f"Duplicate rows found for {algorithm}")
        selected.sort(key=lambda row: row["seed"])
        means = [row["mean_eval_return"] for row in selected]
        settings = selected[0]
        summaries.append(
            {
                "algorithm": algorithm,
                "n_training_seeds": len(selected),
                "mean_return": statistics.mean(means),
                "std_return_across_training_seeds": (
                    statistics.stdev(means) if len(means) > 1 else 0.0
                ),
                "mean_return_std_across_episodes": statistics.mean(
                    row["std_eval_return"] for row in selected
                ),
                "learning_rate": settings["learning_rate"],
                "gamma": settings["gamma"],
                "architecture": settings["architecture"],
            }
        )
    return summaries


def write_reports(
    comparison_dir: Path,
    rows: list[dict[str, Any]],
    baseline: dict[str, Any],
) -> tuple[Path, Path]:
    summaries = _summaries(rows)
    summary_path = comparison_dir / "comparison_summary.csv"
    fields = (
        "row_type",
        "algorithm",
        "training_seed",
        "evaluation_seed",
        "episodes_per_checkpoint",
        "mean_return",
        "std_return_across_episodes",
        "mean_return_across_training_seeds",
        "std_return_across_training_seeds",
        "learning_rate",
        "gamma",
        "architecture",
    )
    with summary_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "row_type": "checkpoint",
                    "algorithm": row["algorithm"],
                    "training_seed": row["seed"],
                    "evaluation_seed": row["evaluation_seed"],
                    "episodes_per_checkpoint": row["evaluation_episodes"],
                    "mean_return": row["mean_eval_return"],
                    "std_return_across_episodes": row["std_eval_return"],
                    "learning_rate": row["learning_rate"],
                    "gamma": row["gamma"],
                    "architecture": json.dumps(row["architecture"]),
                }
            )
        for row in summaries:
            writer.writerow(
                {
                    "row_type": "algorithm_summary",
                    "algorithm": row["algorithm"],
                    "training_seed": "0,1,2",
                    "evaluation_seed": rows[0]["evaluation_seed"],
                    "episodes_per_checkpoint": rows[0]["evaluation_episodes"],
                    "mean_return_across_training_seeds": row["mean_return"],
                    "std_return_across_training_seeds": (
                        row["std_return_across_training_seeds"]
                    ),
                    "learning_rate": row["learning_rate"],
                    "gamma": row["gamma"],
                    "architecture": json.dumps(row["architecture"]),
                }
            )
        writer.writerow(
            {
                "row_type": "random_baseline",
                "algorithm": BASELINE_NAME,
                "training_seed": "n/a",
                "evaluation_seed": baseline["evaluation_seed"],
                "episodes_per_checkpoint": baseline["evaluation_episodes"],
                "mean_return": baseline["mean_eval_return"],
                "std_return_across_episodes": baseline["std_eval_return"],
                "architecture": "RandomAgent",
            }
        )

    figure = go.Figure()
    for seed in sorted({row["seed"] for row in rows}):
        selected = [
            next(
                row
                for row in rows
                if row["algorithm"] == algorithm and row["seed"] == seed
            )
            for algorithm in ALGORITHMS
        ]
        figure.add_trace(
            go.Bar(
                name=f"Seed {seed}",
                x=[row["algorithm"].upper() for row in selected],
                y=[row["mean_eval_return"] for row in selected],
                error_y={
                    "type": "data",
                    "array": [row["std_eval_return"] for row in selected],
                    "visible": True,
                },
                customdata=[
                    [
                        row["evaluation_episodes"],
                        row["learning_rate"],
                        row["gamma"],
                        row["std_eval_return"],
                    ]
                    for row in selected
                ],
                hovertemplate=(
                    "%{x}<br>mean return=%{y:.2f}"
                    "<br>SD across episodes=%{customdata[3]:.2f}"
                    "<br>episodes=%{customdata[0]}"
                    "<br>learning_rate=%{customdata[1]}"
                    "<br>gamma=%{customdata[2]}<extra></extra>"
                ),
            )
        )
    figure.add_trace(
        go.Bar(
            name="Random baseline",
            x=["RANDOM"],
            y=[baseline["mean_eval_return"]],
            error_y={
                "type": "data",
                "array": [baseline["std_eval_return"]],
                "visible": True,
            },
            customdata=[
                [baseline["evaluation_episodes"], baseline["std_eval_return"]]
            ],
            hovertemplate=(
                "Random baseline<br>mean return=%{y:.2f}"
                "<br>SD across episodes=%{customdata[1]:.2f}"
                "<br>episodes=%{customdata[0]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=(
            "Final greedy evaluation: four agents and random baseline "
            "(50 episodes per checkpoint)"
        ),
        xaxis_title="Algorithm",
        yaxis_title="Mean episode return",
        barmode="group",
        height=650,
        width=1100,
    )
    html_path = comparison_dir / "final_comparison.html"
    figure.write_html(html_path, include_plotlyjs=True)
    return html_path, summary_path


def run_comparison(
    config: dict[str, Any],
    comparison_dir: Path,
    *,
    resume: bool = False,
) -> Path:
    if resume:
        comparison_dir = comparison_dir.resolve()
        if not (comparison_dir / "runs").is_dir():
            raise FileNotFoundError(f"Missing runs directory in {comparison_dir}")
        rows = _read_completed(comparison_dir / "comparison_runs.csv", config)
    else:
        comparison_dir.mkdir(parents=True, exist_ok=False)
        (comparison_dir / "runs").mkdir()
        (comparison_dir / "checkpoints").mkdir()
        base_config_dir = comparison_dir / "base_configs"
        base_config_dir.mkdir()
        shutil.copyfile(
            config["source_config_path"],
            comparison_dir / "comparison_config.yaml",
        )
        for algorithm in ("ppo", "rainbow"):
            settings = config["models"][algorithm]
            shutil.copyfile(
                settings["base_config_path"],
                base_config_dir / settings["base_config_path"].name,
            )
        rows = []

    expected = _expected_keys(config)
    completed = {(row["algorithm"], row["seed"]) for row in rows}
    remaining = len(expected) - len(completed)
    print(
        f"{'Resuming' if resume else 'Starting'} {comparison_dir}: "
        f"{len(completed)}/{len(expected)} model-seed runs complete; "
        f"{remaining} training runs and "
        f"{remaining * config['evaluation_episodes']} agent evaluation episodes "
        "remain."
    )
    csv_path = comparison_dir / "comparison_runs.csv"
    if not resume:
        with csv_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=RUN_FIELDS)
            writer.writeheader()
            output_file.flush()

    baseline_summary_path = comparison_dir / "random_baseline.json"
    if baseline_summary_path.is_file():
        baseline = _read_baseline(comparison_dir, config)
        print(
            f"Random baseline already evaluated: "
            f"mean return={baseline['mean_eval_return']:.2f}"
        )
    else:
        print(
            f"\nEvaluating random baseline over "
            f"{config['evaluation_episodes']} episodes "
            f"(environment seeds {config['evaluation_seed']}–"
            f"{config['evaluation_seed'] + config['evaluation_episodes'] - 1})."
        )
        baseline = _run_baseline(config, comparison_dir)

    with csv_path.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=RUN_FIELDS)
        for algorithm in ALGORITHMS:
            for seed in config["seeds"]:
                key = (algorithm, seed)
                if key in completed:
                    continue
                print(
                    f"\nRun {len(completed) + 1}/{len(expected)}: "
                    f"{algorithm.upper()}, training seed={seed}, "
                    f"steps={config['steps']}"
                )
                row = _run_one(algorithm, seed, config, comparison_dir)
                writer.writerow(
                    {
                        **row,
                        "architecture": json.dumps(row["architecture"]),
                    }
                )
                output_file.flush()
                rows.append(row)
                completed.add(key)

    if completed != expected:
        raise RuntimeError(
            f"Final comparison incomplete: {len(completed)}/{len(expected)} runs"
        )
    html_path, summary_path = write_reports(comparison_dir, rows, baseline)
    print(f"\nComparison report: {html_path}")
    print(f"Summary CSV: {summary_path}")
    for summary in _summaries(rows):
        print(
            f"{summary['algorithm'].upper()}: "
            f"{summary['mean_return']:.2f} +/- "
            f"{summary['std_return_across_training_seeds']:.2f} "
            "(SD across training seeds)"
        )
    print(
        f"RANDOM baseline: {baseline['mean_eval_return']:.2f} +/- "
        f"{baseline['std_eval_return']:.2f} (SD across episodes)"
    )
    return comparison_dir


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Train and compare the selected DQN, Dueling, PPO, and Rainbow "
            "configurations."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "final_model_comparison.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and show the experiment budget without training",
    )
    args = parser.parse_args()
    if args.resume is not None and args.output_dir is not None:
        parser.error("--output-dir cannot be combined with --resume")

    if args.resume is not None:
        comparison_dir = args.resume.resolve()
        saved_config = comparison_dir / "comparison_config.yaml"
        if not saved_config.is_file():
            parser.error(f"Missing saved comparison config: {saved_config}")
        config = load_config(saved_config, comparison_dir / "base_configs")
    else:
        config_path = args.config.resolve()
        config = load_config(config_path)
        config["source_config_path"] = config_path
        output_root = args.output_dir or project_root / config["output_dir"]
        run_id = datetime.now().astimezone().strftime(
            "final_comparison_%Y%m%d_%H%M%S_%f"
        )
        comparison_dir = output_root.resolve() / run_id

    total_runs = len(_expected_keys(config))
    if args.dry_run:
        completed_count = 0
        if args.resume is not None:
            completed_count = len(
                _read_completed(comparison_dir / "comparison_runs.csv", config)
            )
        remaining = total_runs - completed_count
        print(
            f"{completed_count}/{total_runs} runs complete; "
            f"{remaining} training runs of {config['steps']:,} steps and "
            f"{remaining * config['evaluation_episodes']} agent greedy evaluation "
            f"episodes remain, plus a 50-episode random baseline "
            f"{'(already saved)' if (comparison_dir / 'random_baseline.json').is_file() else '(if not yet evaluated)'}. "
            f"A new comparison requires "
            f"{total_runs * config['steps']:,} training steps."
        )
        return
    run_comparison(config, comparison_dir, resume=args.resume is not None)


if __name__ == "__main__":
    main()
