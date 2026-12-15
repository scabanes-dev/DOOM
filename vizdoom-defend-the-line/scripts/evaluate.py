import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.agents.random_agent import RandomAgent
from src.env_wrapper import make_env
from src.networks import (
    DEFAULT_CONV_FILTERS,
    DEFAULT_HEAD_SIZE,
    DQNNetwork,
    DuelingDQNNetwork,
)


def evaluate(
    episodes: int,
    seed: int,
    render: bool,
    model_path: Path | None = None,
    render_delay: float = 0.0,
) -> dict[str, float | list[float]]:
    if render_delay < 0:
        raise ValueError("render_delay must be non-negative")
    env = make_env(render_mode="human" if render else None)
    env.action_space.seed(seed)
    returns: list[float] = []
    lengths: list[int] = []

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        q_net = None
        if model_path is None:
            agent = RandomAgent(env.action_space)
            policy_name = "Random baseline"
        else:
            checkpoint = torch.load(
                model_path,
                map_location=device,
                weights_only=True,
            )
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                raise ValueError(f"Invalid agent checkpoint: {model_path}")
            algorithm = checkpoint.get("algorithm", "dqn")
            if algorithm not in ("dqn", "dueling"):
                raise ValueError(
                    f"Unsupported checkpoint algorithm {algorithm!r}: {model_path}"
                )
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
                conv_filters=architecture.get(
                    "conv_filters",
                    DEFAULT_CONV_FILTERS,
                ),
                head_size=architecture.get("head_size", DEFAULT_HEAD_SIZE),
            ).to(device)
            q_net.load_state_dict(checkpoint["model_state_dict"])
            q_net.eval()
            policy_name = (
                "DQN (greedy)"
                if algorithm == "dqn"
                else "Dueling DQN (greedy)"
            )

        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            episode_return = 0.0
            episode_length = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                if q_net is None:
                    action = agent.act()
                else:
                    state_tensor = torch.as_tensor(
                        state,
                        dtype=torch.uint8,
                        device=device,
                    ).unsqueeze(0)
                    with torch.no_grad():
                        action = int(q_net(state_tensor).argmax(dim=1).item())

                state, reward, terminated, truncated, _ = env.step(action)
                if render and render_delay:
                    time.sleep(render_delay)
                episode_return += float(reward)
                episode_length += 1

            returns.append(episode_return)
            lengths.append(episode_length)
            print(
                f"Episode {episode + 1:>3}: "
                f"return={episode_return:.1f}, length={episode_length}"
            )
    finally:
        env.close()

    print(
        f"\n{policy_name} over {episodes} episodes: "
        f"return={np.mean(returns):.2f} +/- {np.std(returns):.2f}, "
        f"length={np.mean(lengths):.1f}"
    )
    return {
        "episode_returns": returns,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a random, DQN, or Dueling DQN policy on "
            "ViZDoom Defend the Line."
        )
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--render-delay",
        type=float,
        default=0.0,
        help="seconds to pause after each rendered action",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="trained-agent checkpoint to evaluate; defaults to the random baseline",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.render_delay < 0:
        parser.error("--render-delay must be non-negative")
    evaluate(args.episodes, args.seed, args.render, args.model, args.render_delay)


if __name__ == "__main__":
    main()