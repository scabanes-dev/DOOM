import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.rllib_env import make_rllib_env, register_rllib_env


def _greedy_action(module, observation: np.ndarray) -> int:
    from ray.rllib.core import Columns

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


def evaluate(
    checkpoint_path: Path,
    episodes: int,
    seed: int,
    render: bool,
    render_delay: float,
    output_path: Path | None,
) -> dict[str, Any]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if render_delay < 0:
        raise ValueError("render_delay must be non-negative")

    try:
        import ray
        from ray.rllib.algorithms.algorithm import Algorithm
    except ImportError as exc:
        raise RuntimeError(
            "Ray RLlib is optional. Create the separate RLlib environment using "
            "requirements-rllib.txt before evaluation."
        ) from exc

    ray_started_here = not ray.is_initialized()
    if ray_started_here:
        ray.init(include_dashboard=False, ignore_reinit_error=True, num_cpus=2)

    algorithm = None
    env = None
    try:
        register_rllib_env()
        algorithm = Algorithm.from_checkpoint(str(checkpoint_path))
        module = algorithm.get_module()
        env = make_rllib_env({"render_mode": "human" if render else None})
        returns: list[float] = []
        lengths: list[int] = []
        rows: list[dict[str, int | float]] = []

        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            episode_return = 0.0
            episode_length = 0
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action = _greedy_action(module, observation)
                observation, reward, terminated, truncated, _ = env.step(action)
                if render and render_delay:
                    time.sleep(render_delay)
                episode_return += float(reward)
                episode_length += 1

            returns.append(episode_return)
            lengths.append(episode_length)
            rows.append(
                {
                    "episode": episode + 1,
                    "seed": seed + episode,
                    "episode_return": episode_return,
                    "episode_length": episode_length,
                }
            )
            print(
                f"Episode {episode + 1:>3}: "
                f"return={episode_return:.1f}, length={episode_length}"
            )

        print(
            f"\nRLlib policy over {episodes} episodes: "
            f"return={statistics.mean(returns):.2f} +/- "
            f"{statistics.pstdev(returns):.2f}, "
            f"length={statistics.mean(lengths):.1f}"
        )

        if output_path is None:
            timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
            output_path = Path("results/rllib_evaluations") / (
                f"{checkpoint_path.parent.name}_{timestamp}_seed{seed}.csv"
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=[
                    "episode",
                    "seed",
                    "episode_return",
                    "episode_length",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "checkpoint": str(checkpoint_path),
            "episodes": episodes,
            "seed": seed,
            "mean_return": statistics.mean(returns),
            "std_return": statistics.pstdev(returns),
            "mean_episode_length": statistics.mean(lengths),
            "episode_csv": str(output_path),
        }
        with output_path.with_suffix(".json").open(
            "w",
            encoding="utf-8",
        ) as summary_file:
            json.dump(summary, summary_file, indent=2)
        print(f"Episode results saved to {output_path}")
        return summary
    finally:
        if env is not None:
            env.close()
        if algorithm is not None:
            algorithm.stop()
        if ray_started_here:
            ray.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Greedy evaluation of a PPO or Rainbow RLlib checkpoint."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-delay", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.render_delay < 0:
        parser.error("--render-delay must be non-negative")
    evaluate(
        args.model,
        args.episodes,
        args.seed,
        args.render,
        args.render_delay,
        args.output,
    )


if __name__ == "__main__":
    main()
