import argparse

import numpy as np

from src.agents.random_agent import RandomAgent
from src.env_wrapper import make_env


def evaluate(episodes: int, seed: int, render: bool) -> None:
    env = make_env(render_mode="human" if render else None)
    env.action_space.seed(seed)
    agent = RandomAgent(env.action_space)
    returns: list[float] = []
    lengths: list[int] = []

    try:
        for episode in range(episodes):
            _, _ = env.reset(seed=seed + episode)
            episode_return = 0.0
            episode_length = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = agent.act()
                _, reward, terminated, truncated, _ = env.step(action)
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
        f"\nRandom baseline over {episodes} episodes: "
        f"return={np.mean(returns):.2f} +/- {np.std(returns):.2f}, "
        f"length={np.mean(lengths):.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a random policy on ViZDoom Defend the Line."
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    evaluate(args.episodes, args.seed, args.render)


if __name__ == "__main__":
    main()