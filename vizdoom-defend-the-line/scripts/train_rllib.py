import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.agents.ppo_rllib import build_ppo_config
from src.agents.rainbow_rllib import build_rainbow_config
from src.rllib_env import RLLIB_ENV_NAME, register_rllib_env


ALGORITHMS = {
    "ppo": (build_ppo_config, "ppo.yaml"),
    "rainbow": (build_rainbow_config, "rainbow.yaml"),
}


def load_config(config_path: Path, algorithm: str) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")
    if config.get("algorithm") != algorithm:
        raise ValueError(
            f"Config algorithm must be {algorithm!r}, got {config.get('algorithm')!r}"
        )
    if not isinstance(config.get("model"), dict) or not isinstance(
        config.get("training"), dict
    ):
        raise ValueError("Config must define model and training mappings")
    required_training = (
        {
            "learning_rate",
            "gamma",
            "train_batch_size_per_learner",
            "minibatch_size",
            "num_epochs",
            "clip_param",
            "entropy_coeff",
            "rollout_fragment_length",
        }
        if algorithm == "ppo"
        else {
            "learning_rate",
            "gamma",
            "train_batch_size_per_learner",
            "learning_starts",
            "target_network_update_freq",
            "n_step",
            "num_atoms",
            "v_min",
            "v_max",
            "replay_buffer_capacity",
            "prioritized_replay_alpha",
            "prioritized_replay_beta",
            "rollout_fragment_length",
        }
    )
    if not required_training.issubset(config["training"]):
        missing = sorted(required_training - config["training"].keys())
        raise ValueError(f"Config is missing training settings: {', '.join(missing)}")
    conv_filters = config["model"].get("conv_filters")
    if (
        not isinstance(conv_filters, list)
        or not conv_filters
        or any(
            not isinstance(layer, list)
            or len(layer) != 3
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
                for value in layer
            )
            for layer in conv_filters
        )
    ):
        raise ValueError(
            "model.conv_filters must contain positive "
            "[channels, kernel, stride] lists"
        )

    steps = config.get("steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    seed = config.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    rollout_fragment_length = config["training"].get("rollout_fragment_length")
    if (
        not isinstance(rollout_fragment_length, int)
        or isinstance(rollout_fragment_length, bool)
        or rollout_fragment_length < 1
    ):
        raise ValueError("rollout_fragment_length must be a positive integer")
    return config


def _sampled_steps(result: dict[str, Any]) -> int:
    env_runner_metrics = result.get("env_runners", {})
    for metrics in (env_runner_metrics, result):
        for key in (
            "num_env_steps_sampled_lifetime",
            "num_env_steps_sampled",
            "timesteps_total",
        ):
            value = metrics.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                return int(value)
    raise RuntimeError(
        "RLlib training result did not contain a sampled environment-step counter"
    )


def _optional_metric(metrics: dict[str, Any], key: str) -> float | str:
    value = metrics.get(key)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return ""


def train(
    algorithm_name: str,
    config: dict[str, Any],
    steps: int,
    seed: int,
    output_root: Path,
    *,
    save_checkpoint: bool = True,
) -> Path:
    try:
        import ray
    except ImportError as exc:
        raise RuntimeError(
            "Ray RLlib is optional. Create the separate RLlib environment using "
            "requirements-rllib.txt before training."
        ) from exc
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "RLlib training requires a CUDA-enabled PyTorch build and an available GPU."
        )
    gpu_name = torch.cuda.get_device_name(0)

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    run_id = f"{algorithm_name}_{timestamp}_seed{seed}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file, sort_keys=False)

    config_builder = ALGORITHMS[algorithm_name][0]
    rllib_config = config_builder(
        RLLIB_ENV_NAME,
        config["model"],
        config["training"],
        seed,
    )
    ray_started_here = not ray.is_initialized()
    if ray_started_here:
        ray.init(
            include_dashboard=False,
            ignore_reinit_error=True,
            num_cpus=2,
            num_gpus=1,
        )

    algorithm = None
    metrics_path = run_dir / "training_metrics.csv"
    start_time = time.perf_counter()
    sampled_steps = 0
    training_iteration = 0
    try:
        if ray.cluster_resources().get("GPU", 0) < 1:
            raise RuntimeError(
                "RLlib training requires one GPU resource in the active Ray cluster."
            )
        print(f"Training learner on GPU: {gpu_name}")
        register_rllib_env()
        algorithm = rllib_config.build()
        with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
            fieldnames = [
                "training_iteration",
                "sampled_steps",
                "episode_return_mean",
                "episode_len_mean",
                "time_this_iter_s",
            ]
            writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
            writer.writeheader()
            metrics_file.flush()

            while sampled_steps < steps:
                iteration_start = time.perf_counter()
                result = algorithm.train()
                training_iteration = int(
                    result.get("training_iteration", training_iteration + 1)
                )
                sampled_steps = _sampled_steps(result)
                env_runner_metrics = result.get("env_runners", {})
                row = {
                    "training_iteration": training_iteration,
                    "sampled_steps": sampled_steps,
                    "episode_return_mean": _optional_metric(
                        env_runner_metrics,
                        "episode_return_mean",
                    ),
                    "episode_len_mean": _optional_metric(
                        env_runner_metrics,
                        "episode_len_mean",
                    ),
                    "time_this_iter_s": round(
                        time.perf_counter() - iteration_start,
                        3,
                    ),
                }
                writer.writerow(row)
                metrics_file.flush()
                return_text = row["episode_return_mean"]
                print(
                    f"Iteration {training_iteration}: "
                    f"steps={sampled_steps}/{steps}, "
                    f"mean_return={return_text if return_text != '' else 'n/a'}"
                )

        checkpoint_path = None
        if save_checkpoint:
            checkpoint_dir = run_dir / "checkpoint"
            saved_checkpoint = algorithm.save_to_path(checkpoint_dir.resolve().as_uri())
            checkpoint_path = str(getattr(saved_checkpoint, "path", saved_checkpoint))
        duration_seconds = time.perf_counter() - start_time
        metadata = {
            "algorithm": algorithm_name,
            "run_id": run_id,
            "seed": seed,
            "requested_steps": steps,
            "sampled_steps": sampled_steps,
            "training_iterations": training_iteration,
            "duration_seconds": duration_seconds,
            "device": "cuda:0",
            "gpu_name": gpu_name,
            "checkpoint": checkpoint_path,
        }
        with (run_dir / "metadata.json").open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2)
        if checkpoint_path is not None:
            print(f"Checkpoint saved to {checkpoint_path}")
        print(f"Training metrics saved to {metrics_path}")
        return run_dir
    finally:
        if algorithm is not None:
            algorithm.stop()
        if ray_started_here:
            ray.shutdown()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train PPO or Rainbow using Ray RLlib on ViZDoom."
    )
    parser.add_argument("--algorithm", choices=tuple(ALGORITHMS), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("results/rllib_runs"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and show the run settings without starting Ray",
    )
    args = parser.parse_args()

    config_path = args.config or (
        project_root / "configs" / ALGORITHMS[args.algorithm][1]
    )
    config = load_config(config_path, args.algorithm)
    steps = args.steps if args.steps is not None else config["steps"]
    seed = args.seed if args.seed is not None else config.get("seed", 0)
    if steps < 1:
        parser.error("--steps must be at least 1")
    if args.dry_run:
        print(
            f"Validated {args.algorithm} config from {config_path}: "
            f"{steps} requested environment steps, seed {seed}."
        )
        return

    run_dir = train(
        args.algorithm,
        config,
        steps,
        seed,
        args.output_dir,
    )
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
