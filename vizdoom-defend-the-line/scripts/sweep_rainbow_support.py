import argparse
import csv
import math
import shutil
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import yaml

from scripts.sweep_rllib import _selection_score
from scripts.train_rllib import load_config, train


RUN_FIELDS = [
    "v_min",
    "v_max",
    "seed",
    "requested_steps",
    "sampled_steps",
    "selection_mean_return",
    "selection_iterations",
    "duration_seconds",
    "run_id",
    "metrics_csv",
]


def load_sweep_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file)
    if not isinstance(raw_config, dict) or raw_config.get("algorithm") != "rainbow":
        raise ValueError("Support sweep config must specify algorithm: rainbow")

    base_config_name = raw_config.get("base_config")
    if not isinstance(base_config_name, str) or not base_config_name:
        raise ValueError("base_config must be a non-empty filename")
    base_config_path = (config_path.parent / base_config_name).resolve()
    base_config = load_config(base_config_path, "rainbow")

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

    raw_supports = raw_config.get("support_ranges")
    if not isinstance(raw_supports, list) or not raw_supports:
        raise ValueError("support_ranges must be a non-empty list")
    support_ranges = []
    seen = set()
    for support in raw_supports:
        if not isinstance(support, dict) or set(support) != {"v_min", "v_max"}:
            raise ValueError("Each support range must contain v_min and v_max")
        v_min = support["v_min"]
        v_max = support["v_max"]
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in (v_min, v_max)
        ):
            raise ValueError("Support bounds must be finite numbers")
        if v_min >= v_max:
            raise ValueError("Each support range must have v_min < v_max")
        key = (float(v_min), float(v_max))
        if key in seen:
            raise ValueError(f"Duplicate support range: {key}")
        seen.add(key)
        support_ranges.append({"v_min": key[0], "v_max": key[1]})

    output_dir = raw_config.get("output_dir", "results/rllib_sweeps")
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("output_dir must be a non-empty path string")

    return {
        "base_config_path": base_config_path,
        "base_config": base_config,
        "steps": steps,
        "seeds": seeds,
        "selection_iterations": selection_iterations,
        "support_ranges": support_ranges,
        "output_dir": output_dir,
        "source_config_path": config_path.resolve(),
    }


def _support_id(support: dict[str, float]) -> str:
    def format_bound(value: float) -> str:
        return f"{value:g}".replace("-", "m").replace(".", "p")

    return (
        f"vmin_{format_bound(support['v_min'])}_"
        f"vmax_{format_bound(support['v_max'])}"
    )


def _write_reports(sweep_dir: Path, run_rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[(row["v_min"], row["v_max"])].append(row)

    summaries = []
    for (v_min, v_max), rows in grouped.items():
        scores = [row["selection_mean_return"] for row in rows]
        summaries.append(
            {
                "v_min": v_min,
                "v_max": v_max,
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
    summaries.sort(key=lambda row: (row["v_min"], row["v_max"]))

    summary_path = sweep_dir / "support_sweep_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    labels = [
        f"[{row['v_min']:g}, {row['v_max']:g}]" for row in summaries
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=[row["mean_selection_return"] for row in summaries],
            error_y={
                "type": "data",
                "array":[
                    row["std_return_across_seeds"] or 0.0 for row in summaries
                ],
                "visible": True,
            },
            text=[f"{row['mean_selection_return']:.2f}" for row in summaries],
            textposition="outside",
            hovertemplate=(
                "Soporte=%{x}<br>Retorno medio=%{y:.2f}"
                "<br>DE entre seeds=%{error_y.array:.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Rainbow: comparación del soporte C51",
        xaxis_title="Rango de soporte [v_min, v_max]",
        yaxis_title="Retorno medio de las últimas iteraciones",
        height=650,
        width=1100,
        showlegend=False,
    )
    report_path = sweep_dir / "support_sweep_comparison.html"
    fig.write_html(report_path, include_plotlyjs=True)
    print(f"Per-seed results: {sweep_dir / 'support_sweep_runs.csv'}")
    print(f"Aggregated results: {summary_path}")
    print(f"Comparison chart: {report_path}")


def run_sweep(config: dict[str, Any], sweep_dir: Path) -> Path:
    sweep_dir.mkdir(parents=True, exist_ok=False)
    runs_dir = sweep_dir / "runs"
    runs_dir.mkdir()
    shutil.copyfile(config["source_config_path"], sweep_dir / "sweep_config.yaml")
    shutil.copyfile(config["base_config_path"], sweep_dir / "base_config.yaml")

    total_runs = len(config["support_ranges"]) * len(config["seeds"])
    print(
        f"Starting {sweep_dir}: {total_runs} runs, "
        f"{config['steps']:,} steps per run, "
        f"{total_runs * config['steps']:,} total steps."
    )
    run_rows = []
    runs_csv = sweep_dir / "support_sweep_runs.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as runs_file:
        writer = csv.DictWriter(runs_file, fieldnames=RUN_FIELDS)
        writer.writeheader()
        runs_file.flush()

        for support in config["support_ranges"]:
            support_dir = runs_dir / _support_id(support)
            support_dir.mkdir()
            for seed in config["seeds"]:
                training_config = {
                    **config["base_config"],
                    "steps": config["steps"],
                    "seed": seed,
                    "training": {
                        **config["base_config"]["training"],
                        **support,
                    },
                }
                print(
                    f"\nRun {len(run_rows) + 1}/{total_runs}: Rainbow, "
                    f"support=[{support['v_min']:g}, {support['v_max']:g}], "
                    f"seed={seed}"
                )
                run_dir = train(
                    "rainbow",
                    training_config,
                    config["steps"],
                    seed,
                    support_dir,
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
                    metadata = yaml.safe_load(metadata_file)
                row = {
                    "v_min": support["v_min"],
                    "v_max": support["v_max"],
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

    _write_reports(sweep_dir, run_rows)
    return sweep_dir


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Screen Rainbow C51 support ranges with fixed hyperparameters."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "rainbow_support_sweep.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_sweep_config(args.config.resolve())
    total_runs = len(config["support_ranges"]) * len(config["seeds"])
    if args.dry_run:
        print(
            f"{total_runs} runs; {config['steps']:,} steps each; "
            f"{total_runs * config['steps']:,} total steps."
        )
        for support in config["support_ranges"]:
            print(f"support=[{support['v_min']:g}, {support['v_max']:g}]")
        return

    output_root = (args.output_dir or project_root / config["output_dir"]).resolve()
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    sweep_dir = output_root / f"rainbow_support_sweep_{timestamp}"
    run_sweep(config, sweep_dir)


if __name__ == "__main__":
    main()
