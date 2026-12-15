import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots


EXPECTED_SEEDS = {0, 1, 2}
COLORS = {
    "ppo": "#1f77b4",
    "rainbow": "#ff7f0e",
}
LINE_DASHES = ("solid", "dash", "dot")


def _read_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs = []
    for run_dir in sorted(runs_dir.iterdir()):
        metadata_path = run_dir / "metadata.json"
        if not run_dir.is_dir() or not metadata_path.is_file():
            continue

        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        algorithm = metadata["algorithm"]
        if algorithm not in COLORS:
            continue

        metrics_path = run_dir / "training_metrics.csv"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing training metrics: {metrics_path}")
        with metrics_path.open(newline="", encoding="utf-8") as metrics_file:
            rows = [
                {
                    "training_iteration": int(row["training_iteration"]),
                    "sampled_steps": int(row["sampled_steps"]),
                    "episode_return_mean": (
                        float(row["episode_return_mean"])
                        if row["episode_return_mean"]
                        else None
                    ),
                    "episode_len_mean": (
                        float(row["episode_len_mean"])
                        if row["episode_len_mean"]
                        else None
                    ),
                    "time_this_iter_s": (
                        float(row["time_this_iter_s"])
                        if row["time_this_iter_s"]
                        else None
                    ),
                }
                for row in csv.DictReader(metrics_file)
            ]
        if not rows:
            raise ValueError(f"No training metric rows found in {metrics_path}")

        runs.append(
            {
                "algorithm": algorithm,
                "seed": int(metadata["seed"]),
                "run_id": metadata["run_id"],
                "rows": rows,
            }
        )

    for algorithm in COLORS:
        seeds = {run["seed"] for run in runs if run["algorithm"] == algorithm}
        if seeds != EXPECTED_SEEDS:
            raise ValueError(
                f"Expected seeds {sorted(EXPECTED_SEEDS)} for {algorithm}, "
                f"found {sorted(seeds)}"
            )
    return sorted(runs, key=lambda run: (run["algorithm"], run["seed"]))


def _moving_average(values: list[float | None], window: int) -> list[float | None]:
    averages = []
    for index in range(len(values)):
        sample = [
            value
            for value in values[max(0, index - window + 1) : index + 1]
            if value is not None
        ]
        averages.append(statistics.mean(sample) if sample else None)
    return averages


def build_training_report(
    runs_dir: Path,
    output_path: Path | None = None,
    window: int = 5,
) -> Path:
    if window < 1:
        raise ValueError("window must be at least 1")
    runs_dir = runs_dir.resolve()
    runs = _read_runs(runs_dir)
    output_path = output_path or runs_dir / "rllib_training_results.html"

    fig = make_subplots(
        rows=4,
        cols=1,
        vertical_spacing=0.07,
        row_heights=[0.2, 0.42, 0.2, 0.18],
        specs=[
            [{"type": "table"}],
            [{"type": "scatter"}],
            [{"type": "scatter"}],
            [{"type": "scatter"}],
        ],
        subplot_titles=(
            None,
            "Retorno medio durante el entrenamiento",
            "Longitud media de episodio",
            "Tiempo por iteración de entrenamiento",
        ),
    )

    table_columns = {
        "Algoritmo": [],
        "Seed": [],
        "Pasos muestreados": [],
        "Iteraciones": [],
        f"Retorno medio (últimas {window} iteraciones)": [],
        "Duración de entrenamiento (s)": [],
    }
    for run in runs:
        algorithm = run["algorithm"]
        seed = run["seed"]
        rows = run["rows"]
        returns = [row["episode_return_mean"] for row in rows]
        smoothed_returns = _moving_average(returns, window)
        last_smoothed_return = next(
            (value for value in reversed(smoothed_returns) if value is not None),
            None,
        )
        table_columns["Algoritmo"].append(algorithm.upper())
        table_columns["Seed"].append(seed)
        table_columns["Pasos muestreados"].append(rows[-1]["sampled_steps"])
        table_columns["Iteraciones"].append(rows[-1]["training_iteration"])
        table_columns[f"Retorno medio (últimas {window} iteraciones)"].append(
            f"{last_smoothed_return:.2f}" if last_smoothed_return is not None else "n/a"
        )
        table_columns["Duración de entrenamiento (s)"].append(
            f"{sum(row['time_this_iter_s'] or 0.0 for row in rows):.1f}"
        )

        label = f"{algorithm.upper()} seed {seed}"
        color = COLORS[algorithm]
        dash = LINE_DASHES[seed % len(LINE_DASHES)]
        steps = [row["sampled_steps"] for row in rows]
        iterations = [row["training_iteration"] for row in rows]
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=returns,
                mode="lines",
                name=f"{label} (raw)",
                line={"color": color, "width": 1, "dash": dash},
                opacity=0.2,
                showlegend=False,
                hovertemplate=(
                    f"{label}<br>Pasos=%{{x}}<br>Retorno=%{{y:.2f}}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=smoothed_returns,
                mode="lines",
                name=label,
                line={"color": color, "width": 2.5, "dash": dash},
                hovertemplate=(
                    f"{label}<br>Pasos=%{{x}}<br>"
                    f"Media móvil ({window})=%{{y:.2f}}<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )
        for row_number, metric, y_title in (
            (3, "episode_len_mean", "Longitud media"),
            (4, "time_this_iter_s", "Segundos"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=steps if row_number == 3 else iterations,
                    y=[row[metric] for row in rows],
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    showlegend=False,
                    line={"color": color, "dash": dash},
                    hovertemplate=(
                        f"{label}<br>{y_title}=%{{y:.2f}}<extra></extra>"
                    ),
                ),
                row=row_number,
                col=1,
            )

    fig.add_trace(
        go.Table(
            header={
                "values": [f"<b>{column}</b>" for column in table_columns],
                "fill_color": "paleturquoise",
                "align": "left",
            },
            cells={
                "values": list(table_columns.values()),
                "fill_color": "lavender",
                "align": "left",
            },
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Pasos de entorno muestreados", row=2, col=1)
    fig.update_xaxes(title_text="Pasos de entorno muestreados", row=3, col=1)
    fig.update_xaxes(title_text="Iteración", row=4, col=1)
    fig.update_yaxes(title_text="Retorno", row=2, col=1)
    fig.update_yaxes(title_text="Longitud", row=3, col=1)
    fig.update_yaxes(title_text="Segundos", row=4, col=1)
    fig.update_layout(
        title="PPO y Rainbow: progreso del entrenamiento",
        height=1250,
        width=1500,
        hovermode="x unified",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)
    print(f"Training progress report saved to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an interactive PPO and Rainbow training progress report."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("results/rllib_runs/final_tuned_50k_20261212"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be at least 1")
    build_training_report(args.runs_dir, args.output, args.window)


if __name__ == "__main__":
    main()
