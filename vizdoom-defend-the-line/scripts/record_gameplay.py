"""Record greedy evaluation gameplay of trained agents as animated GIFs."""

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.env_wrapper import make_env
from src.networks import (
    DEFAULT_CONV_FILTERS,
    DEFAULT_HEAD_SIZE,
    DQNNetwork,
    DuelingDQNNetwork,
)
from src.rllib_env import make_rllib_env, register_rllib_env


def _load_torch_policy(
    model_path: Path, env
) -> tuple[Callable[[np.ndarray], int], str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid agent checkpoint: {model_path}")

    algorithm = checkpoint.get("algorithm", "dqn")
    if algorithm not in ("dqn", "dueling"):
        raise ValueError(f"Unsupported checkpoint algorithm {algorithm!r}: {model_path}")

    observation_shape = tuple(checkpoint["observation_shape"])
    if observation_shape != env.observation_space.shape:
        raise ValueError(
            "Checkpoint observation shape does not match the environment: "
            f"{observation_shape} != {env.observation_space.shape}"
        )
    if checkpoint["n_actions"] != env.action_space.n:
        raise ValueError(
            "Checkpoint action count does not match the environment: "
            f"{checkpoint['n_actions']} != {env.action_space.n}"
        )

    network_class = DQNNetwork if algorithm == "dqn" else DuelingDQNNetwork
    architecture = checkpoint.get("architecture", {})
    q_net = network_class(
        input_channels=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        input_shape=observation_shape,
        conv_filters=architecture.get("conv_filters", DEFAULT_CONV_FILTERS),
        head_size=architecture.get("head_size", DEFAULT_HEAD_SIZE),
    ).to(device)
    q_net.load_state_dict(checkpoint["model_state_dict"])
    q_net.eval()

    def act(state: np.ndarray) -> int:
        state_tensor = torch.as_tensor(
            state, dtype=torch.uint8, device=device
        ).unsqueeze(0)
        with torch.no_grad():
            return int(q_net(state_tensor).argmax(dim=1).item())

    label = "DQN" if algorithm == "dqn" else "Dueling DQN"
    return act, label


def _load_rllib_policy(
    checkpoint_path: Path, algo_name: str
) -> tuple[Callable[[np.ndarray], int], str, Callable[[], None]]:
    import ray
    from ray.rllib.algorithms.algorithm import Algorithm
    from ray.rllib.core import Columns

    ray_started_here = not ray.is_initialized()
    if ray_started_here:
        ray.init(include_dashboard=False, ignore_reinit_error=True, num_cpus=2)

    register_rllib_env()
    algorithm = Algorithm.from_checkpoint(str(checkpoint_path.resolve()))
    module = algorithm.get_module()

    def act(observation: np.ndarray) -> int:
        observation_batch = torch.as_tensor(observation).unsqueeze(0)
        with torch.inference_mode():
            output = module.forward_inference({Columns.OBS: observation_batch})
            if Columns.ACTIONS in output:
                action = output[Columns.ACTIONS]
            else:
                distribution_class = module.get_inference_action_dist_cls()
                distribution = distribution_class.from_logits(
                    output[Columns.ACTION_DIST_INPUTS]
                )
                action = distribution.to_deterministic().sample()
        return int(action.reshape(-1)[0].item())

    def cleanup() -> None:
        algorithm.stop()
        if ray_started_here:
            ray.shutdown()

    label = "PPO (RLlib)" if algo_name == "ppo" else "Rainbow (RLlib)"
    return act, label, cleanup


def _annotate_frame(
    frame: np.ndarray,
    title: str,
    step: int,
    episode_return: float,
    scale: int,
) -> Image.Image:
    img = Image.fromarray(frame)
    if scale > 1:
        img = img.resize(
            (img.width * scale, img.height * scale),
            resample=Image.Resampling.NEAREST,
        )

    bar_height = 28
    canvas = Image.new("RGB", (img.width, img.height + bar_height), (18, 18, 24))
    canvas.paste(img, (0, bar_height))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    text = f"{title}   |   Step: {step:>3}   |   Return: {episode_return:>5.1f}"
    draw.text((10, 8), text, fill=(240, 240, 245), font=font)
    return canvas


def record_episodes(
    algo: str,
    model_path: Path,
    output_path: Path,
    episodes: int,
    seed: int,
    select: str,
    fps: float,
    scale: int,
    title: str | None,
) -> None:
    is_rllib = algo in ("ppo", "rainbow")
    cleanup: Callable[[], None] | None = None
    env = None

    try:
        if is_rllib:
            act_fn, default_title, cleanup = _load_rllib_policy(model_path, algo)
            env = make_rllib_env({"render_mode": "rgb_array"})
        else:
            env = make_env(render_mode="rgb_array")
            act_fn, default_title = _load_torch_policy(model_path, env)

        banner_title = title or default_title
        recorded_episodes: list[tuple[float, int, list[Image.Image]]] = []

        for ep in range(episodes):
            state, _ = env.reset(seed=seed + ep)
            frames: list[Image.Image] = []
            episode_return = 0.0
            step = 0
            terminated = False
            truncated = False

            frame = env.render()
            if frame is not None:
                frames.append(
                    _annotate_frame(frame, banner_title, step, episode_return, scale)
                )

            while not (terminated or truncated):
                action = act_fn(state)
                state, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
                step += 1

                frame = env.render()
                if frame is not None:
                    frames.append(
                        _annotate_frame(
                            frame, banner_title, step, episode_return, scale
                        )
                    )

            print(
                f"[{banner_title}] Episode {ep + 1}/{episodes} (seed={seed + ep}): "
                f"return={episode_return:.1f}, length={step}, frames={len(frames)}"
            )
            recorded_episodes.append((episode_return, seed + ep, frames))

        if select == "best":
            best_return, best_seed, chosen_frames = max(
                recorded_episodes, key=lambda item: item[0]
            )
            print(
                f"Selected best episode: seed={best_seed}, return={best_return:.1f}, "
                f"frames={len(chosen_frames)}"
            )
        elif select == "first":
            best_return, best_seed, chosen_frames = recorded_episodes[0]
        else:
            chosen_frames = [f for _, _, ep_frames in recorded_episodes for f in ep_frames]

        if not chosen_frames:
            raise RuntimeError("No frames were captured from the environment.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        duration_ms = max(10, int(round(1000.0 / fps)))
        chosen_frames[0].save(
            output_path,
            save_all=True,
            append_images=chosen_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Saved GIF to {output_path} ({size_mb:.2f} MB)")
    finally:
        if env is not None:
            env.close()
        if cleanup is not None:
            cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record trained ViZDoom agent gameplay as an animated GIF."
    )
    parser.add_argument(
        "--algo",
        choices=["dqn", "dueling", "ppo", "rainbow"],
        required=True,
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument(
        "--select",
        choices=["best", "first", "all"],
        default="best",
        help="which episode(s) to save into the GIF",
    )
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    record_episodes(
        algo=args.algo,
        model_path=args.model,
        output_path=args.output,
        episodes=args.episodes,
        seed=args.seed,
        select=args.select,
        fps=args.fps,
        scale=args.scale,
        title=args.title,
    )


if __name__ == "__main__":
    main()
