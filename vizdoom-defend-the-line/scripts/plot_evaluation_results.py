import argparse
import csv
import re
import statistics
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots


EPISODE_PATTERN = re.compile(
    r"Episode\s+(\d+): return=(-?\d+(?:\.\d+)?), length=(\d+)"
)
RUNS = (
    ("random", "Random", None),
    ("dqn_seed0", "DQN seed 0", "dqn"),
    ("dqn_seed1", "DQN seed 1", "dqn"),
    ("dqn_seed2", "DQN seed 2", "dqn"),
    ("dueling_seed0", "Dueling DQN seed 0", "dueling"),
    ("dueling_seed1", "Dueling DQN seed 1", "dueling"),
    ("dueling_seed2", "Dueling DQN seed 2", "dueling"),
)
COLORS = {
    "random": "#7f7f7f",
    "dqn": "#1f77b4",
    "dueling": "#ff7f0e",
}


def _read_evaluation(path: Path, label: str, algorithm: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation output: {path}")
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = raw.decode(encoding)
    episodes = [
        {
            "episode": int(match.group(1)),
            "episode_return": float(match.group(2)),
            "episode_length": int(match.group(3)),
        }
        for match in EPISODE_PATTERN.finditer(text)
    ]
    if not episodes:
        raise ValueError(f"No episode results found in evaluation output: {path}")
    returns = [row["episode_return"] for row in episodes]
    lengths = [row["episode_length"] for row in episodes]
    return {
        "label": label,
        "algorithm": algorithm,
        "episodes": episodes,
        "episode_count": len(episodes),
        "mean_return": statistics.mean(returns),
        "std_return": statistics.pstdev(returns),
        "mean_episode_length": statistics.mean(lengths),
    }


def _load_runs(results_dir: Path) -> list[dict[str, Any]]:
    return [
        _read_evaluation(results_dir / f"{stem}.txt", label, algorithm or "random")
        for stem, label, algorithm in RUNS
    ]


def _write_summary_csv(runs: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "model",
                "algorithm",
                "episodes",
                "mean_return",
                "std_return_across_episodes",
                "mean_episode_length",
            ],
        )
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "model": run["label"],
                    "algorithm": run["algorithm"],
                    "episodes": run["episode_count"],
                    "mean_return": run["mean_return"],
                    "std_return_across_episodes": run["std_return"],
                    "mean_episode_length": run["mean_episode_length"],
                }
            )

        for algorithm, label in (
            ("dqn", "DQN mean across training seeds"),
            ("dueling", "Dueling DQN mean across training seeds"),
        ):
            selected = [run for run in runs if run["algorithm"] == algorithm]
            model_means = [run["mean_return"] for run in selected]
            model_lengths = [run["mean_episode_length"] for run in selected]
            writer.writerow(
                {
                    "model": label,
                    "algorithm": algorithm,
                    "episodes": sum(run["episode_count"] for run in selected),
                    "mean_return": statistics.mean(model_means),
                    "std_return_across_episodes": "",
                    "mean_episode_length": statistics.mean(model_lengths),
                }
            )


def _write_html(runs: list[dict[str, Any]], output_path: Path) -> None:
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.16,
        row_heights=[0.58, 0.42],
        specs=[[{"type": "bar"}], [{"type": "table"}]],
        subplot_titles=(
            "Retorno greedy en los episodios de evaluación",
            "Resumen por checkpoint (media ± desviación típica entre episodios)",
        ),
    )
    labels = [run["label"] for run in runs]
    means = [run["mean_return"] for run in runs]
    deviations = [run["std_return"] for run in runs]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=means,
            marker_color=[COLORS[run["algorithm"]] for run in runs],
            error_y={"type": "data", "array": deviations, "visible": True},
            text=[f"{value:.2f}" for value in means],
            textposition="outside",
            hovertemplate=(
                "%{x}<br>Retorno medio=%{y:.2f}<br>"
                "Desv. entre episodios=%{error_y.array:.2f}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    random_mean = runs[0]["mean_return"]
    fig.add_hline(
        y=random_mean,
        line_dash="dash",
        line_color=COLORS["random"],
        annotation_text=f"Media Random: {random_mean:.2f}",
        row=1,
        col=1,
    )

    table_values = [
        labels,
        [run["episode_count"] for run in runs],
        [f"{run['mean_return']:.2f} ± {run['std_return']:.2f}" for run in runs],
        [f"{run['mean_episode_length']:.1f}" for run in runs],
    ]
    fig.add_trace(
        go.Table(
            header={
                "values": [
                    "Política / checkpoint",
                    "Episodios",
                    "Retorno medio ± DE",
                    "Longitud media",
                ],
                "fill_color": "paleturquoise",
                "align": "left",
            },
            cells={
                "values": table_values,
                "fill_color": "lavender",
                "align": "left",
            },
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Retorno por episodio", row=1, col=1)
    fig.update_layout(
        title="Evaluación final: Random, DQN y Dueling DQN",
        height=850,
        width=1300,
        showlegend=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)


def build_evaluation_report(results_dir: Path) -> tuple[Path, Path]:
    results_dir = results_dir.resolve()
    runs = _load_runs(results_dir)
    html_path = results_dir / "evaluation_comparison.html"
    csv_path = results_dir / "evaluation_summary.csv"
    _write_html(runs, html_path)
    _write_summary_csv(runs, csv_path)

    for algorithm in ("dqn", "dueling"):
        selected = [run for run in runs if run["algorithm"] == algorithm]
        model_means = [run["mean_return"] for run in selected]
        print(
            f"{algorithm.upper()}: "
            f"mean={statistics.mean(model_means):.2f}, "
            f"std across training seeds={statistics.stdev(model_means):.2f}"
        )
    random_run = runs[0]
    print(
        f"Random: mean={random_run['mean_return']:.2f}, "
        f"std across episodes={random_run['std_return']:.2f}"
    )
    print(f"HTML report: {html_path}")
    print(f"CSV summary: {csv_path}")
    return html_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a comparison report from saved evaluation logs."
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    build_evaluation_report(args.results_dir)


if __name__ == "__main__":
    main()
