import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots


RUN_ID_PATTERN = re.compile(r"^(ppo|rainbow)_.+_seed(\d+)$")
EXPECTED_SEEDS = {0, 1, 2}
COLORS = {
    "ppo": "#1f77b4",
    "rainbow": "#ff7f0e",
}


def _load_runs(results_dir: Path) -> list[dict[str, Any]]:
    results_dir = results_dir.resolve()
    summaries = sorted(results_dir.glob("*.json"))
    if not summaries:
        raise FileNotFoundError(f"No evaluation summaries found in {results_dir}")

    runs = []
    seen: set[tuple[str, int]] = set()
    for summary_path in summaries:
        with summary_path.open(encoding="utf-8") as summary_file:
            summary = json.load(summary_file)

        checkpoint = Path(summary["checkpoint"])
        match = RUN_ID_PATTERN.fullmatch(checkpoint.parent.name)
        if match is None:
            raise ValueError(f"Unrecognized RLlib run ID in {summary_path}")

        algorithm, seed_text = match.groups()
        training_seed = int(seed_text)
        key = (algorithm, training_seed)
        if key in seen:
            raise ValueError(f"Duplicate evaluation for {algorithm} seed {training_seed}")
        seen.add(key)

        training_metrics_path = checkpoint.parent / "training_metrics.csv"
        if not training_metrics_path.is_file():
            raise FileNotFoundError(
                f"Training metrics missing for {algorithm} seed {training_seed}: "
                f"{training_metrics_path}"
            )
        with training_metrics_path.open(
            newline="",
            encoding="utf-8",
        ) as metrics_file:
            training_curve = [
                {
                    "sampled_steps": int(row["sampled_steps"]),
                    "episode_return_mean": float(row["episode_return_mean"]),
                }
                for row in csv.DictReader(metrics_file)
                if row["episode_return_mean"] != ""
            ]
        if not training_curve:
            raise ValueError(
                f"No training return metrics found for {algorithm} seed "
                f"{training_seed}"
            )

        runs.append(
            {
                "algorithm": algorithm,
                "training_seed": training_seed,
                "evaluation_seed": int(summary["seed"]),
                "episode_count": int(summary["episodes"]),
                "mean_return": float(summary["mean_return"]),
                "std_return": float(summary["std_return"]),
                "mean_episode_length": float(summary["mean_episode_length"]),
                "training_curve": training_curve,
            }
        )

    for algorithm in ("ppo", "rainbow"):
        seeds = {
            run["training_seed"]
            for run in runs
            if run["algorithm"] == algorithm
        }
        if seeds != EXPECTED_SEEDS:
            raise ValueError(
                f"Expected seeds {sorted(EXPECTED_SEEDS)} for {algorithm}, "
                f"found {sorted(seeds)}"
            )

    episode_counts = {run["episode_count"] for run in runs}
    evaluation_seeds = {run["evaluation_seed"] for run in runs}
    if len(episode_counts) != 1 or len(evaluation_seeds) != 1:
        raise ValueError(
            "All checkpoints must use the same evaluation episode count and seed"
        )
    if episode_counts != {50}:
        raise ValueError("Final comparison requires 50 evaluation episodes per checkpoint")

    return sorted(runs, key=lambda run: (run["algorithm"], run["training_seed"]))


def _write_summary_csv(runs: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_type",
        "algorithm",
        "training_seed",
        "evaluation_seed",
        "episodes_per_checkpoint",
        "mean_return",
        "std_return_across_episodes",
        "mean_return_across_training_seeds",
        "std_return_across_training_seeds",
        "mean_episode_length",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "row_type": "checkpoint",
                    "algorithm": run["algorithm"],
                    "training_seed": run["training_seed"],
                    "evaluation_seed": run["evaluation_seed"],
                    "episodes_per_checkpoint": run["episode_count"],
                    "mean_return": run["mean_return"],
                    "std_return_across_episodes": run["std_return"],
                    "mean_episode_length": run["mean_episode_length"],
                }
            )

        for algorithm in ("ppo", "rainbow"):
            selected = [run for run in runs if run["algorithm"] == algorithm]
            means = [run["mean_return"] for run in selected]
            writer.writerow(
                {
                    "row_type": "algorithm_summary",
                    "algorithm": algorithm,
                    "training_seed": "0,1,2",
                    "evaluation_seed": selected[0]["evaluation_seed"],
                    "episodes_per_checkpoint": selected[0]["episode_count"],
                    "mean_return_across_training_seeds": statistics.mean(means),
                    "std_return_across_training_seeds": statistics.stdev(means),
                    "mean_episode_length": statistics.mean(
                        run["mean_episode_length"] for run in selected
                    ),
                }
            )


def _write_html(runs: list[dict[str, Any]], output_path: Path) -> None:
    summaries = {}
    for algorithm in ("ppo", "rainbow"):
        selected = [run for run in runs if run["algorithm"] == algorithm]
        means = [run["mean_return"] for run in selected]
        summaries[algorithm] = {
            "mean_return": statistics.mean(means),
            "std_return": statistics.stdev(means),
            "mean_episode_length": statistics.mean(
                run["mean_episode_length"] for run in selected
            ),
        }

    labels = [
        f"{run['algorithm'].upper()} seed {run['training_seed']}"
        for run in runs
    ]
    fig = make_subplots(
        rows=3,
        cols=1,
        vertical_spacing=0.12,
        row_heights=[0.35, 0.4, 0.25],
        specs=[[{"type": "bar"}], [{"type": "scatter"}], [{"type": "table"}]],
        subplot_titles=(
            "Retorno greedy por checkpoint (media ± DE entre episodios)",
            "Retorno medio durante el entrenamiento",
            "Resumen por algoritmo (media ± DE entre seeds de entrenamiento)",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[run["mean_return"] for run in runs],
            marker_color=[COLORS[run["algorithm"]] for run in runs],
            error_y={
                "type": "data",
                "array": [run["std_return"] for run in runs],
                "visible": True,
            },
            text=[f"{run['mean_return']:.2f}" for run in runs],
            textposition="outside",
            hovertemplate=(
                "%{x}<br>Retorno medio=%{y:.2f}"
                "<br>DE entre episodios=%{error_y.array:.2f}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    line_dashes = ("solid", "dash", "dot")
    for run in runs:
        seed = run["training_seed"]
        fig.add_trace(
            go.Scatter(
                x=[row["sampled_steps"] for row in run["training_curve"]],
                y=[row["episode_return_mean"] for row in run["training_curve"]],
                mode="lines",
                name=f"{run['algorithm'].upper()} seed {seed}",
                line={
                    "color": COLORS[run["algorithm"]],
                    "dash": line_dashes[seed % len(line_dashes)],
                },
                hovertemplate=(
                    f"{run['algorithm'].upper()} seed {seed}"
                    "<br>Pasos=%{x}<br>Retorno medio=%{y:.2f}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

    summary_rows = [summaries[algorithm] for algorithm in ("ppo", "rainbow")]
    fig.add_trace(
        go.Table(
            header={
                "values": [
                    "Algoritmo",
                    "Seeds",
                    "Episodios por seed",
                    "Retorno medio ± DE entre seeds",
                    "Longitud media",
                ],
                "fill_color": "paleturquoise",
                "align": "left",
            },
            cells={
                "values": [
                    ["PPO", "Rainbow"],
                    ["0, 1, 2", "0, 1, 2"],
                    [runs[0]["episode_count"], runs[0]["episode_count"]],
                    [
                        f"{row['mean_return']:.2f} ± {row['std_return']:.2f}"
                        for row in summary_rows
                    ],
                    [f"{row['mean_episode_length']:.1f}" for row in summary_rows],
                ],
                "fill_color": "lavender",
                "align": "left",
            },
        ),
        row=3,
        col=1,
    )
    fig.update_yaxes(title_text="Retorno por episodio", row=1, col=1)
    fig.update_yaxes(title_text="Retorno medio", row=2, col=1)
    fig.update_xaxes(title_text="Pasos de entorno muestreados", row=2, col=1)
    fig.update_layout(
        title=(
            "Resultados finales PPO vs Rainbow: entrenamiento y evaluación "
            f"({runs[0]['episode_count']} episodios; seed de evaluación "
            f"{runs[0]['evaluation_seed']})"
        ),
        height=1250,
        width=1300,
        showlegend=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)


def build_evaluation_report(
    results_dir: Path,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    runs = _load_runs(results_dir)
    output_dir = output_dir or (
        Path("results") / "evaluations" / results_dir.name
    )
    output_dir = output_dir.resolve()
    html_path = output_dir / "evaluation_comparison.html"
    csv_path = output_dir / "evaluation_summary.csv"
    _write_html(runs, html_path)
    _write_summary_csv(runs, csv_path)
    print(f"HTML report: {html_path}")
    print(f"CSV summary: {csv_path}")
    return html_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an HTML comparison of final PPO and Rainbow evaluations."
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    build_evaluation_report(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
