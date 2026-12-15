import argparse
import csv
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots


def read_runs(runs_dir: Path) -> list[dict]:
    csv_paths = sorted(
        list(runs_dir.glob("dqn_*.csv"))
        + list(runs_dir.glob("dueling_*.csv"))
    )
    if not csv_paths:
        raise FileNotFoundError(
            f"No DQN or Dueling DQN CSV files found in {runs_dir}"
        )

    runs = []
    for csv_path in csv_paths:
        metadata_path = csv_path.with_suffix(".json")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing run metadata file: {metadata_path}")
        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        with csv_path.open(newline="", encoding="utf-8") as metrics_file:
            rows = list(csv.DictReader(metrics_file))
        runs.append({"metadata": metadata, "rows": rows})
    return runs


def moving_average(values: list[float], window: int) -> list[float]:
    averages = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        sample = values[start : index + 1]
        averages.append(sum(sample) / len(sample))
    return averages


def build_results_html(runs_dir: Path, output: Path, window: int) -> None:
    runs = read_runs(runs_dir)
    fig = make_subplots(
        rows=4,
        cols=1,
        vertical_spacing=0.06,
        row_heights=[0.2, 0.48, 0.16, 0.16],
        specs=[
            [{"type": "table"}],
            [{"type": "scatter"}],
            [{"type": "scatter"}],
            [{"type": "scatter"}],
        ],
        subplot_titles=(
            None,
            "Retorno por episodio",
            "Pérdida media por episodio",
            "Epsilon",
        ),
    )

    table_columns = {
        "Run": [],
        "Algorithm": [],
        "Seed": [],
        "Episodes": [],
        "Gamma": [],
        "Learning rate": [],
        "Batch": [],
        f"Mean return (last {window})": [],
    }
    colors = qualitative.Plotly

    for run_index, run in enumerate(runs):
        metadata = run["metadata"]
        params = metadata["parameters"]
        rows = run["rows"]
        run_id = metadata["run_id"]
        algorithm = params.get("algorithm", run_id.split("_", 1)[0])

        returns = [float(row["episode_return"]) for row in rows]
        episodes = [int(row["episode"]) for row in rows]
        table_columns["Run"].append(run_id)
        table_columns["Algorithm"].append(algorithm)
        table_columns["Seed"].append(params["seed"])
        table_columns["Episodes"].append(len(rows))
        table_columns["Gamma"].append(params["gamma"])
        table_columns["Learning rate"].append(params["learning_rate"])
        table_columns["Batch"].append(params["batch_size"])
        table_columns[f"Mean return (last {window})"].append(
            f"{moving_average(returns, window)[-1]:.2f}" if returns else "n/a"
        )

        if not rows:
            continue

        color = colors[run_index % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=returns,
                mode="lines",
                name=f"{run_id} retorno",
                legendgroup=run_id,
                opacity=0.3,
                line={"color": color, "width": 1},
                hovertemplate="Episodio %{x}<br>Retorno %{y:.2f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=moving_average(returns, window),
                mode="lines",
                name=f"{run_id} media móvil",
                legendgroup=run_id,
                line={"color": color, "width": 2.5},
                hovertemplate="Episodio %{x}<br>Media %{y:.2f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

        losses = [
            float(row["mean_loss"]) if row["mean_loss"] else None for row in rows
        ]
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=losses,
                mode="lines",
                name=f"{run_id} pérdida",
                legendgroup=run_id,
                line={"color": color},
                hovertemplate="Episodio %{x}<br>Pérdida %{y:.4f}<extra></extra>",
            ),
            row=3,
            col=1,
        )
        epsilons = [float(row["epsilon"]) for row in rows]
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=epsilons,
                mode="lines",
                name=f"{run_id} epsilon",
                legendgroup=run_id,
                line={"color": color},
                hovertemplate="Episodio %{x}<br>Epsilon %{y:.3f}<extra></extra>",
            ),
            row=4,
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
    fig.update_xaxes(title_text="Episodio", row=2, col=1)
    fig.update_xaxes(title_text="Episodio", row=3, col=1)
    fig.update_xaxes(title_text="Episodio", row=4, col=1)
    fig.update_yaxes(title_text="Retorno", row=2, col=1)
    fig.update_yaxes(title_text="MSE", row=3, col=1)
    fig.update_yaxes(title_text="Epsilon", row=4, col=1)
    fig.update_layout(
        title="DQN y Dueling DQN: progreso del entrenamiento",
        height=1200,
        width=1500,
        hovermode="x unified",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output, include_plotlyjs=True)
    print(f"Interactive training report saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an interactive DQN and Dueling DQN training report."
    )
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument(
        "--output",
        default="results/runs/dqn_training_results.html",
    )
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be at least 1")
    build_results_html(Path(args.runs_dir), Path(args.output), args.window)


if __name__ == "__main__":
    main()
