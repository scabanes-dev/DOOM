import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import TypedDict

import torch

from src.agents.dqn import DQNAgent
from src.agents.dueling_dqn import DuelingDQNAgent
from src.env_wrapper import make_env
from src.networks import (
    DEFAULT_CONV_FILTERS,
    DEFAULT_HEAD_SIZE,
    DQNNetwork,
    DuelingDQNNetwork,
)


class TrainingResult(TypedDict):
    run_id: str
    csv_path: str
    metadata_path: str
    episodes_completed: int
    episode_returns: list[float]
    duration_seconds: float


def train(
    args: argparse.Namespace,
    *,
    architecture: dict | None = None,
    save_checkpoint: bool = True,
    generate_report: bool = True,
) -> TrainingResult:
    start_time = time.perf_counter()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = (
        f"{args.algorithm}_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}"
        f"_seed{args.seed}"
    )
    csv_path = log_dir / f"{run_id}.csv"      
    metadata_path = log_dir / f"{run_id}.json"
    metadata = {
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "parameters": vars(args),
    }
    if architecture is not None:
        metadata["architecture"] = architecture
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    fieldnames = [
        "episode",
        "step",
        "episode_return",
        "episode_length",
        "epsilon",
        "mean_loss",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        writer.writeheader()
        log_file.flush()

        env = make_env()
        try:
            env.action_space.seed(args.seed)
            torch.manual_seed(args.seed)
            architecture_settings = architecture or {}
            network_settings = {
                "input_shape": env.observation_space.shape,
                "conv_filters": architecture_settings.get(
                    "conv_filters",
                    DEFAULT_CONV_FILTERS,
                ),
                "head_size": architecture_settings.get(
                    "head_size",
                    DEFAULT_HEAD_SIZE,
                ),
            }
            if args.algorithm == "dqn":
                q_net = DQNNetwork(
                    input_channels=env.observation_space.shape[0],
                    n_actions=env.action_space.n,
                    **network_settings,
                )
                agent_type = DQNAgent
            else:
                q_net = DuelingDQNNetwork(
                    input_channels=env.observation_space.shape[0],
                    n_actions=env.action_space.n,
                    **network_settings,
                )
                agent_type = DuelingDQNAgent
            agent = agent_type(
                q_net=q_net,
                n_actions=env.action_space.n,
                observation_shape=env.observation_space.shape,
                buffer_size=args.buffer_size,
                batch_size=args.batch_size,
                learning_starts=args.learning_starts,
                target_update_freq=args.target_update_freq,
                gamma=args.gamma,
                learning_rate=args.learning_rate,
                epsilon_end=args.min_epsilon,
                epsilon_decay_steps=args.epsilon_decay_steps,
                seed=args.seed,
            )

            episode = 0
            episode_return = 0.0
            episode_length = 0
            episode_losses: list[float] = []
            episode_returns: list[float] = []
            state, _ = env.reset(seed=args.seed)

            for step in range(1, args.steps + 1):
                epsilon = agent.epsilon(step)
                action = agent.choose_action(state, epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)

                agent.buffer.store(state, action, reward, next_state, terminated)
                episode_return += float(reward)
                episode_length += 1

                state = next_state
                loss = agent.update()
                if loss is not None:
                    episode_losses.append(loss)

                if step % agent.target_update_freq == 0:
                    agent.sync_target_network()

                if terminated or truncated:
                    episode += 1
                    episode_returns.append(episode_return)
                    mean_loss = (
                        sum(episode_losses) / len(episode_losses)
                        if episode_losses
                        else None
                    )
                    writer.writerow(
                        {
                            "episode": episode,
                            "step": step,
                            "episode_return": episode_return,
                            "episode_length": episode_length,
                            "epsilon": epsilon,
                            "mean_loss": mean_loss if mean_loss is not None else "",
                        }
                    )
                    log_file.flush()
                    loss_text = f"{mean_loss:.4f}" if mean_loss is not None else "n/a"
                    print(
                        f"Episode {episode:>3}: step={step}, "
                        f"return={episode_return:.1f}, length={episode_length}, "
                        f"epsilon={epsilon:.3f}, loss={loss_text}"
                    )
                    state, _ = env.reset()
                    episode_return = 0.0
                    episode_length = 0
                    episode_losses.clear()

            if save_checkpoint:
                save_path = Path(args.save_path)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "algorithm": args.algorithm,
                        "model_state_dict": agent.q_net.state_dict(),
                        "n_actions": int(agent.n_actions),
                        "observation_shape": tuple(
                            int(size) for size in agent.observation_shape
                        ),
                        "architecture": {
                            "conv_filters": [
                                list(layer)
                                for layer in network_settings["conv_filters"]
                            ],
                            "head_size": network_settings["head_size"],
                        },
                    },
                    save_path,
                )
                print(f"Saved {args.algorithm} weights to {save_path}")
            print(f"Episode metrics saved to {csv_path}")
            print(f"Run parameters saved to {metadata_path}")

            if generate_report:
                from scripts.plot_results_html import build_results_html

                report_path = log_dir / "dqn_training_results.html"
                build_results_html(log_dir, report_path, window=50)
        finally:
            env.close()

    duration_seconds = time.perf_counter() - start_time
    metadata["duration_seconds"] = duration_seconds
    metadata["episodes_completed"] = len(episode_returns)
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
    print(f"Training time: {duration_seconds:.1f} seconds")

    return {
        "run_id": run_id,
        "csv_path": str(csv_path),
        "metadata_path": str(metadata_path),
        "episodes_completed": len(episode_returns),
        "episode_returns": episode_returns,
        "duration_seconds": duration_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DQN or Dueling DQN on ViZDoom Defend the Line."
    )
    parser.add_argument(
        "--algorithm",
        choices=("dqn", "dueling"),
        default="dqn",
    )
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--buffer-size", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--target-update-freq", type=int, default=1_000)
    parser.add_argument("--epsilon-decay-steps", type=int, default=40_000)
    parser.add_argument("--min-epsilon", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--save-path")
    parser.add_argument("--log-dir", default="results/runs")
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.buffer_size < args.batch_size:
        parser.error("--buffer-size must be at least --batch-size")
    if args.learning_starts < args.batch_size:
        parser.error("--learning-starts must be at least --batch-size")
    if args.target_update_freq < 1 or args.epsilon_decay_steps < 1:
        parser.error(
            "--target-update-freq and --epsilon-decay-steps must be positive"
        )
    if not 0.0 <= args.min_epsilon <= 1.0:
        parser.error("--min-epsilon must be between 0 and 1")
    if args.learning_rate <= 0 or not 0.0 <= args.gamma <= 1.0:
        parser.error("--learning-rate must be positive and --gamma between 0 and 1")
    if args.save_path is None:
        args.save_path = (
            "results/models/dqn.pt"
            if args.algorithm == "dqn"
            else f"results/models/dueling_seed{args.seed}.pt"
        )

    train(args)


if __name__ == "__main__":
    main()
