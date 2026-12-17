"""Export preprocessing stages and CNN activation maps for presentation slides."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn

from src.env_wrapper import make_env
from src.networks import (
    DEFAULT_CONV_FILTERS,
    DEFAULT_HEAD_SIZE,
    DQNNetwork,
    DuelingDQNNetwork,
)


def _save_grid(
    maps: np.ndarray,
    out_path: Path,
    title: str,
    n_show: int = 16,
    cmap: str = "inferno",
) -> None:
    """Save the top-n_show most active feature maps as a clean grid."""
    # Rank channels by mean activation so dead ReLU channels don't clutter the visual.
    energies = maps.mean(axis=(1, 2))
    top_indices = np.argsort(energies)[::-1][:n_show]
    selected = maps[top_indices]

    cols = 4
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#121218")
    axes_flat = np.atleast_1d(axes).ravel()

    vmax = float(selected.max()) if selected.max() > 0 else 1.0
    for idx, ax in enumerate(axes_flat):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2c2c38")
        if idx < len(selected):
            ax.imshow(selected[idx], cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest")
            ax.set_title(f"ch {top_indices[idx]}", color="#c8c8d4", fontsize=7, pad=2)
        else:
            ax.set_visible(False)

    fig.suptitle(title, color="#f0f0f5", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)


def _save_frame_stack(stack: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, stack.shape[0], figsize=(8.5, 2.4), dpi=180)
    fig.patch.set_facecolor("#121218")
    labels = [f"t - {stack.shape[0] - 1 - i}" if i < stack.shape[0] - 1 else "t (actual)" for i in range(stack.shape[0])]

    for idx, ax in enumerate(axes):
        ax.imshow(stack[idx], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(labels[idx], color="#f0f0f5", fontsize=9, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#3a3a4a")

    fig.suptitle("Frame Stack (4 × 84 × 84)", color="#f0f0f5", fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)


def _save_full_pipeline(
    rgb: np.ndarray,
    gray: np.ndarray,
    resized: np.ndarray,
    stack: np.ndarray,
    conv_outputs: list[tuple[str, str, np.ndarray]],
    out_path: Path,
) -> None:
    n_convs = len(conv_outputs)
    total_cols = 4 + n_convs
    fig, axes = plt.subplots(1, total_cols, figsize=(3.0 * total_cols, 3.2), dpi=200)
    fig.patch.set_facecolor("#121218")

    # 1. Original RGB
    axes[0].imshow(rgb)
    axes[0].set_title(f"1. Original RGB\n{rgb.shape[1]}×{rgb.shape[0]}×3", color="#f0f0f5", fontsize=9, pad=6)

    # 2. Grayscale
    axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"2. Blanco y negro\n{gray.shape[1]}×{gray.shape[0]}×1", color="#f0f0f5", fontsize=9, pad=6)

    # 3. Resized 84x84
    axes[2].imshow(resized, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[2].set_title("3. Píxeles reducidos\n84×84", color="#f0f0f5", fontsize=9, pad=6)

    # 4. Frame stack (2x2 montage)
    top_row = np.hstack([stack[0], stack[1]])
    bot_row = np.hstack([stack[2], stack[3]])
    montage = np.vstack([top_row, bot_row])
    axes[3].imshow(montage, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[3].set_title("4. Frame Stack\n4×84×84", color="#f0f0f5", fontsize=9, pad=6)

    # 5+. Conv feature maps (3x3 montage of top-9 channels)
    for i, (name, spec, fmap) in enumerate(conv_outputs):
        energies = fmap.mean(axis=(1, 2))
        top9 = fmap[np.argsort(energies)[::-1][:9]]
        ch, fh, fw = fmap.shape
        rows_list = [np.hstack([top9[r * 3 + c] for c in range(3)]) for r in range(3)]
        grid = np.vstack(rows_list)
        axes[4 + i].imshow(grid, cmap="inferno", interpolation="nearest")
        axes[4 + i].set_title(
            f"{5 + i}. {name}\n{spec} → {ch}×{fh}×{fw}",
            color="#f0f0f5",
            fontsize=8.5,
            pad=6,
        )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#3a3a4a")

    fig.suptitle(
        "Pipeline de visión: Preprocesado y Convoluciones (Dueling DQN)",
        color="#ffffff",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)


def export_frames(
    model_path: Path,
    output_dir: Path,
    seed: int,
    target_step: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    algorithm = checkpoint.get("algorithm", "dueling")
    observation_shape = tuple(checkpoint["observation_shape"])
    architecture = checkpoint.get("architecture", {})

    env = make_env(render_mode="rgb_array")
    try:
        network_class = DQNNetwork if algorithm == "dqn" else DuelingDQNNetwork
        q_net = network_class(
            input_channels=env.observation_space.shape[0],
            n_actions=env.action_space.n,
            input_shape=observation_shape,
            conv_filters=architecture.get("conv_filters", DEFAULT_CONV_FILTERS),
            head_size=architecture.get("head_size", DEFAULT_HEAD_SIZE),
        ).to(device)
        q_net.load_state_dict(checkpoint["model_state_dict"])
        q_net.eval()

        state, _ = env.reset(seed=seed)
        step = 0
        terminated = False
        truncated = False
        while step < target_step and not (terminated or truncated):
            state_tensor = torch.as_tensor(state, dtype=torch.uint8, device=device).unsqueeze(0)
            with torch.no_grad():
                action = int(q_net(state_tensor).argmax(dim=1).item())
            state, _, terminated, truncated, _ = env.step(action)
            step += 1

        rgb_frame = env.render()
        if rgb_frame is None:
            raise RuntimeError("Failed to render rgb_array frame.")

        gray_img = Image.fromarray(rgb_frame).convert("L")
        gray_arr = np.asarray(gray_img, dtype=np.uint8)
        resized_arr = state[-1]  # Exact 84x84 frame produced by ScreenStack

        output_dir.mkdir(parents=True, exist_ok=True)

        # Save individual preprocessing stages
        Image.fromarray(rgb_frame).save(output_dir / "01_original_320x240.png")
        gray_img.save(output_dir / "02_grayscale_320x240.png")
        Image.fromarray(resized_arr).save(output_dir / "03_resized_84x84_raw.png")
        Image.fromarray(resized_arr).resize((336, 336), resample=Image.Resampling.NEAREST).save(
            output_dir / "03_resized_84x84_pixelado.png"
        )
        _save_frame_stack(state, output_dir / "04_frame_stack_4x84x84.png")

        # Extract intermediate activations after each ReLU in q_net.features
        x = torch.as_tensor(state, dtype=torch.uint8, device=device).unsqueeze(0).float().div(255.0)
        conv_outputs: list[tuple[str, str, np.ndarray]] = []
        conv_idx = 0
        last_conv: nn.Conv2d | None = None
        with torch.no_grad():
            for layer in q_net.features:
                x = layer(x)
                if isinstance(layer, nn.Conv2d):
                    last_conv = layer
                elif isinstance(layer, nn.ReLU):
                    conv_idx += 1
                    fmap = x.squeeze(0).cpu().numpy()
                    name = f"Conv{conv_idx} + ReLU"
                    if last_conv is not None:
                        kh, kw = last_conv.kernel_size
                        sh = last_conv.stride[0]
                        spec = f"{last_conv.out_channels} filtros {kh}×{kw}, stride={sh}"
                    else:
                        spec = f"{fmap.shape[0]} filtros"
                    conv_outputs.append((name, spec, fmap))
                    ch, fh, fw = fmap.shape
                    _save_grid(
                        fmap,
                        output_dir / f"0{4 + conv_idx}_conv{conv_idx}_activaciones.png",
                        title=f"{name} ({spec} → {ch}×{fh}×{fw})",
                    )

        _save_full_pipeline(
            rgb_frame,
            gray_arr,
            resized_arr,
            state,
            conv_outputs,
            output_dir / "00_pipeline_completo.png",
        )
        print(f"Exported all visualization frames at step={step}, seed={seed} to {output_dir}")
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export preprocessing stages and CNN feature maps for slides."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("presentacion/frames_convolucion"),
    )
    parser.add_argument("--seed", type=int, default=204)
    parser.add_argument("--step", type=int, default=45)
    args = parser.parse_args()

    export_frames(args.model, args.output_dir, args.seed, args.step)


if __name__ == "__main__":
    main()
