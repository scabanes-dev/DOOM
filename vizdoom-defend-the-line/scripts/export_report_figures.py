import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter


ALGORITHM_LABELS = {
    "dqn": "DQN",
    "dueling": "Dueling DQN",
    "ppo": "PPO",
    "rainbow": "Rainbow",
    "random": "Baseline aleatorio",
}

ALGORITHM_COLORS = {
    "dqn": "#00639B",
    "dueling": "#BD4F00",
    "ppo": "#1C8266",
    "rainbow": "#9B477D",
    "random": "#4B5259",
}

ALGORITHM_FILL_COLORS = {
    "dqn": "#9EC7E0",
    "dueling": "#EAB996",
    "ppo": "#9BB4AB",
    "rainbow": "#DFC2D6",
    "random": "#B8BDC2",
}

ALGORITHM_CURVE_STYLES = {
    "dqn": {"linestyle": "-", "marker": "o", "markersize": 5.0},
    "dueling": {"linestyle": "--", "marker": "s", "markersize": 4.8},
    "ppo": {"linestyle": "-.", "marker": "^", "markersize": 5.5},
    "rainbow": {"linestyle": (0, (2.2, 1.4)), "marker": "D", "markersize": 4.6},
}

ALGORITHM_BAR_HATCHES = {
    "dqn": "",
    "dueling": "..",
    "ppo": "\\\\",
    "rainbow": "++",
    "random": "//",
}

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "muted_stone",
    ["#F7F5F2", "#DFD6C7", "#A39178", "#473B2E"],
)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing figure source CSV: {path}")
    with path.open(newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def _save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for extension in ("png", "pdf"):
        target = output_dir / f"{stem}.{extension}"
        save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.08}
        if extension == "png":
            save_kwargs["dpi"] = 300
        fig.savefig(target, **save_kwargs)
        saved.append(target)
    plt.close(fig)
    return saved


def _format_steps(value: float, _pos: int) -> str:
    if value == 0:
        return "0"
    if value >= 1000:
        return f"{int(round(value / 1000))}k"
    return f"{int(value)}"


def export_learning_curves(
    points_csv: Path,
    output_dir: Path,
) -> list[Path]:
    rows = _read_csv(points_csv)
    specs = (
        (
            "dqn_dueling_random",
            ("dqn", "dueling"),
            "Curvas de aprendizaje: DQN, Dueling DQN y baseline aleatorio",
            "curvas_dqn_dueling_baseline",
        ),
        (
            "all_models_random",
            ("dqn", "dueling", "ppo", "rainbow"),
            "Curvas de aprendizaje: comparativa de los cuatro modelos",
            "curvas_todos_modelos",
        ),
    )
    saved: list[Path] = []
    for comparison_name, algorithms, title, stem in specs:
        subset = [row for row in rows if row["comparison"] == comparison_name]
        random_rows = [row for row in subset if row["algorithm"] == "random"]
        if not random_rows:
            raise ValueError(f"Missing random baseline in {points_csv} ({comparison_name})")
        random_mean = float(random_rows[0]["mean_return"])

        fig, ax = plt.subplots(figsize=(7.2, 4.3))
        max_step = 0
        for algorithm in algorithms:
            algo_rows = sorted(
                (row for row in subset if row["algorithm"] == algorithm),
                key=lambda row: int(row["sampled_steps"]),
            )
            steps = np.array([int(row["sampled_steps"]) for row in algo_rows])
            means = np.array([float(row["mean_return"]) for row in algo_rows])
            stds = np.array(
                [float(row["std_across_training_seeds"]) for row in algo_rows]
            )
            n_seeds = int(algo_rows[0]["n_training_seeds"])
            max_step = max(max_step, int(steps[-1]))
            color = ALGORITHM_COLORS[algorithm]
            fill_color = ALGORITHM_FILL_COLORS[algorithm]
            curve_style = ALGORITHM_CURVE_STYLES[algorithm]
            label = f"{ALGORITHM_LABELS[algorithm]} ({n_seeds} semillas)"
            ax.plot(
                steps,
                means,
                color=color,
                linewidth=2.2,
                linestyle=curve_style["linestyle"],
                marker=curve_style["marker"],
                markersize=curve_style["markersize"],
                markevery=max(1, len(steps) // 10),
                markeredgecolor="white",
                markeredgewidth=0.7,
                label=label,
            )
            ax.fill_between(
                steps,
                means - stds,
                means + stds,
                color=fill_color,
                alpha=0.28,
                linewidth=0,
            )

        ax.axhline(
            random_mean,
            color=ALGORITHM_COLORS["random"],
            linestyle=(0, (6, 3)),
            linewidth=1.7,
            label=f"Baseline aleatorio (50 ep. eval.; media = {random_mean:.2f})",
        )
        ax.set_title(title, pad=10)
        ax.set_xlabel("Pasos de entorno (entrenamiento)")
        ax.set_ylabel("Retorno medio por episodio (±1 DE)")
        ax.xaxis.set_major_formatter(FuncFormatter(_format_steps))
        ax.set_xlim(0, max_step)
        if comparison_name == "all_models_random":
            ax.set_ylim(6.0, 25.0)
        ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)
        ax.legend(
            loc="upper left",
            ncol=2 if comparison_name == "all_models_random" else 1,
            frameon=True,
            facecolor="white",
            edgecolor="#dddddd",
            framealpha=0.92,
        )
        fig.tight_layout()
        saved.extend(_save_figure(fig, output_dir, stem))
    return saved


def export_lr_gamma_heatmap(
    summary_csv: Path,
    output_dir: Path,
    *,
    algorithms: tuple[str, str],
    score_column: str,
    selected_configs: dict[str, tuple[float, float]],
    title: str,
    colorbar_label: str,
    stem: str,
) -> list[Path]:
    rows = _read_csv(summary_csv)
    filtered = [row for row in rows if row["algorithm"] in algorithms]
    all_scores = [float(row[score_column]) for row in filtered]
    vmin, vmax = min(all_scores), max(all_scores)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), sharey=True)
    image = None
    for ax, algorithm in zip(axes, algorithms):
        algo_rows = [row for row in filtered if row["algorithm"] == algorithm]
        learning_rates = sorted({float(row["learning_rate"]) for row in algo_rows})
        gammas = sorted({float(row["gamma"]) for row in algo_rows})
        score_map = {
            (float(row["learning_rate"]), float(row["gamma"])): float(row[score_column])
            for row in algo_rows
        }
        matrix = np.array(
            [[score_map[(lr, g)] for g in gammas] for lr in learning_rates]
        )
        image = ax.imshow(
            matrix,
            cmap=HEATMAP_CMAP,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            origin="lower",
        )
        ax.set_xticks(range(len(gammas)))
        ax.set_xticklabels([f"{g:g}" for g in gammas])
        ax.set_yticks(range(len(learning_rates)))
        ax.set_yticklabels([f"{lr:g}" for lr in learning_rates])
        ax.set_xlabel("Factor de descuento (γ)")
        ax.set_title(
            ALGORITHM_LABELS[algorithm],
            pad=8,
            color=ALGORITHM_COLORS[algorithm],
        )

        selected = selected_configs.get(algorithm)
        threshold = vmin + 0.68 * (vmax - vmin)
        for row_idx, lr in enumerate(learning_rates):
            for col_idx, gamma in enumerate(gammas):
                value = matrix[row_idx, col_idx]
                text_color = "white" if value >= threshold else "#1A242B"
                is_selected = selected is not None and (
                    np.isclose(lr, selected[0]) and np.isclose(gamma, selected[1])
                )
                ax.text(
                    col_idx,
                    row_idx,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.8,
                    fontweight="bold" if is_selected else "normal",
                )
                if is_selected:
                    ax.add_patch(
                        Rectangle(
                            (col_idx - 0.5, row_idx - 0.5),
                            1.0,
                            1.0,
                            fill=False,
                            edgecolor="#1A242B",
                            linewidth=2.2,
                        )
                    )
                    ax.add_patch(
                        Rectangle(
                            (col_idx - 0.46, row_idx - 0.46),
                            0.92,
                            0.92,
                            fill=False,
                            edgecolor="white",
                            linewidth=0.9,
                        )
                    )

    axes[0].set_ylabel("Tasa de aprendizaje (learning rate)")
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.01)
    fig.subplots_adjust(left=0.10, right=0.87, top=0.84, bottom=0.14, wspace=0.10)
    cbar_ax = fig.add_axes([0.89, 0.14, 0.022, 0.70])
    cbar = fig.colorbar(image, cax=cbar_ax)
    cbar.set_label(colorbar_label, fontsize=9.5)
    return _save_figure(fig, output_dir, stem)


def export_final_greedy_bars(
    comparison_summary_csv: Path,
    output_dir: Path,
) -> list[Path]:
    rows = _read_csv(comparison_summary_csv)
    order = ("dqn", "dueling", "ppo", "rainbow", "random")
    entries: list[dict[str, Any]] = []
    for algorithm in order:
        if algorithm == "random":
            row = next(r for r in rows if r["row_type"] == "random_baseline")
            entries.append(
                {
                    "label": "Baseline\naleatorio\n(50 ep.)",
                    "mean": float(row["mean_return"]),
                    "std": float(row["std_return_across_episodes"]),
                    "color": ALGORITHM_COLORS["random"],
                    "hatch": ALGORITHM_BAR_HATCHES["random"],
                }
            )
        else:
            row = next(
                r
                for r in rows
                if r["row_type"] == "algorithm_summary" and r["algorithm"] == algorithm
            )
            entries.append(
                {
                    "label": f"{ALGORITHM_LABELS[algorithm]}\n(3 semillas)",
                    "mean": float(row["mean_return_across_training_seeds"]),
                    "std": float(row["std_return_across_training_seeds"]),
                    "color": ALGORITHM_COLORS[algorithm],
                    "hatch": ALGORITHM_BAR_HATCHES[algorithm],
                }
            )

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    positions = np.arange(len(entries))
    means = [entry["mean"] for entry in entries]
    stds = [entry["std"] for entry in entries]
    bars = ax.bar(
        positions,
        means,
        yerr=stds,
        capsize=4.5,
        width=0.58,
        color=[entry["color"] for entry in entries],
        edgecolor="#222222",
        linewidth=0.7,
        alpha=0.90,
        error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
    )
    for bar, entry in zip(bars, entries):
        if entry["hatch"]:
            bar.set_hatch(entry["hatch"])
        top = entry["mean"] + entry["std"]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.55,
            f"{entry['mean']:.2f} ± {entry['std']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([entry["label"] for entry in entries])
    ax.set_ylabel("Retorno medio greedy (50 episodios)")
    ax.set_title(
        "Evaluación final separada (ε = 0): media ± DE",
        pad=10,
    )
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) + 3.2)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.7, alpha=0.6)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "evaluacion_final_greedy")


def export_cnn_sweep_summary(
    cnn_summary_csv: Path,
    output_dir: Path,
) -> list[Path]:
    rows = _read_csv(cnn_summary_csv)
    algorithms = ("dqn", "dueling", "ppo", "rainbow")
    selected_ids = {
        "dqn": "cnn_07",
        "dueling": "cnn_03",
        "ppo": "cnn_04",
        "rainbow": "cnn_03",
    }
    architecture_ids = [f"cnn_0{i}" for i in range(1, 10)]
    short_labels = {
        "cnn_01": "cnn_01 (3c, 1×, 512)",
        "cnn_02": "cnn_02 (3c, 0.5×, 256)",
        "cnn_03": "cnn_03 (3c, 2×, 1024)",
        "cnn_04": "cnn_04 (2c, 1×, 1024)",
        "cnn_05": "cnn_05 (2c, 0.5×, 512)",
        "cnn_06": "cnn_06 (2c, 2×, 256)",
        "cnn_07": "cnn_07 (4c, 1×, 256)",
        "cnn_08": "cnn_08 (4c, 0.5×, 1024)",
        "cnn_09": "cnn_09 (4c, 2×, 512)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex=True, sharey=True)
    positions = np.arange(len(architecture_ids))
    for ax, algorithm in zip(axes.flat, algorithms):
        by_id = {
            row["architecture_id"]: row
            for row in rows
            if row["algorithm"] == algorithm
        }
        means = [float(by_id[arch_id]["mean_eval_return"]) for arch_id in architecture_ids]
        stds = [
            float(by_id[arch_id]["std_eval_return_across_seeds"])
            for arch_id in architecture_ids
        ]
        colors = [
            ALGORITHM_COLORS[algorithm]
            if arch_id == selected_ids[algorithm]
            else ALGORITHM_FILL_COLORS[algorithm]
            for arch_id in architecture_ids
        ]
        bars = ax.barh(
            positions,
            means,
            xerr=stds,
            capsize=3,
            color=colors,
            alpha=0.92,
            edgecolor="#333333",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        )
        for bar, arch_id in zip(bars, architecture_ids):
            if arch_id == selected_ids[algorithm]:
                bar.set_edgecolor("#111111")
                bar.set_linewidth(1.5)
        for pos, mean, std, arch_id in zip(positions, means, stds, architecture_ids):
            ax.text(
                mean + std + 0.35,
                pos,
                f"{mean:.1f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold" if arch_id == selected_ids[algorithm] else "normal",
            )
        ax.set_yticks(positions)
        ax.set_yticklabels([short_labels[arch_id] for arch_id in architecture_ids])
        ax.invert_yaxis()
        ax.set_title(
            f"{ALGORITHM_LABELS[algorithm]} (elegida: {selected_ids[algorithm]})",
            pad=6,
            color=ALGORITHM_COLORS[algorithm],
        )
        ax.grid(True, axis="x", linestyle=":", linewidth=0.7, alpha=0.6)

    axes[0, 0].set_xlim(0, 29.5)
    fig.suptitle(
        "Barrido de arquitectura CNN (diseño ortogonal L9 a 10.000 pasos)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.supxlabel(
        "Retorno medio greedy en cribado (10 ep. × 3 semillas)",
        fontsize=10.5,
        y=0.015,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.96])
    return _save_figure(fig, output_dir, "barrido_cnn_l9")


def export_rainbow_support_sweep(
    support_summary_csv: Path,
    output_dir: Path,
) -> list[Path]:
    rows = _read_csv(support_summary_csv)
    labels = [f"[{float(r['v_min']):g}, {float(r['v_max']):g}]" for r in rows]
    means = [float(r["mean_selection_return"]) for r in rows]
    stds = [float(r["std_return_across_seeds"]) for r in rows]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    positions = np.arange(len(labels))
    bars = ax.bar(
        positions,
        means,
        yerr=stds,
        capsize=4.5,
        width=0.50,
        color=ALGORITHM_COLORS["rainbow"],
        edgecolor="#222222",
        linewidth=0.7,
        alpha=0.88,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
    )
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.25,
            f"{mean:.2f} ± {std:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Rango de soporte C51 [v_min, v_max]")
    ax.set_ylabel("Retorno medio final (entrenamiento)")
    ax.set_title("Rainbow: sensibilidad al rango de soporte C51 (3 semillas)", pad=10)
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) + 2.0)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.7, alpha=0.6)
    fig.tight_layout()
    return _save_figure(fig, output_dir, "barrido_rainbow_soporte")


def export_all_figures(project_root: Path, output_dir: Path) -> list[Path]:
    _configure_style()
    results_root = project_root / "results"
    final_dir = (
        results_root
        / "final_comparisons"
        / "final_comparison_20261213_224301_579769"
    )
    saved: list[Path] = []
    saved.extend(
        export_learning_curves(
            final_dir / "learning_curve_points.csv",
            output_dir,
        )
    )
    saved.extend(
        export_lr_gamma_heatmap(
            results_root
            / "sweeps"
            / "sweep_20261208_221422_788661"
            / "sweep_summary.csv",
            output_dir,
            algorithms=("dqn", "dueling"),
            score_column="mean_return_last_episodes",
            selected_configs={"dqn": (5e-5, 0.99), "dueling": (5e-5, 0.90)},
            title="Barrido de hiperparámetros (10.000 pasos, 3 semillas): DQN y Dueling DQN",
            colorbar_label="Retorno medio (últimos 10 ep.)",
            stem="barrido_dqn_dueling",
        )
    )
    saved.extend(
        export_lr_gamma_heatmap(
            results_root
            / "rllib_sweeps"
            / "rllib_sweep_20261210_201333_776508"
            / "sweep_summary.csv",
            output_dir,
            algorithms=("ppo", "rainbow"),
            score_column="mean_selection_return",
            selected_configs={"ppo": (5e-4, 0.90), "rainbow": (5e-5, 0.999)},
            title="Barrido de hiperparámetros RLlib (10.000 pasos, 3 semillas): PPO y Rainbow",
            colorbar_label="Retorno medio (últimas 10 iter.)",
            stem="barrido_ppo_rainbow",
        )
    )
    saved.extend(
        export_final_greedy_bars(
            final_dir / "comparison_summary.csv",
            output_dir,
        )
    )
    saved.extend(
        export_cnn_sweep_summary(
            results_root
            / "cnn_sweeps"
            / "cnn_architecture_sweep_20261213_022542_853283"
            / "sweep_summary.csv",
            output_dir,
        )
    )
    saved.extend(
        export_rainbow_support_sweep(
            results_root
            / "rllib_sweeps"
            / "rainbow_support_sweep_20261212_234738_579329"
            / "support_sweep_summary.csv",
            output_dir,
        )
    )
    return saved


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Export clean Spanish PNG/PDF figures for the final report."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "results" / "figures",
    )
    args = parser.parse_args()
    saved = export_all_figures(project_root, args.output_dir.resolve())
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
