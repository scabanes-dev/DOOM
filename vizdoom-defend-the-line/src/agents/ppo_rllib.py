from typing import Any

from src.agents.rllib_common import apply_common_config


def build_ppo_config(
    env_name: str,
    model_settings: dict[str, Any],
    training_settings: dict[str, Any],
    seed: int,
) -> Any:
    from ray.rllib.algorithms.ppo import PPOConfig

    config = apply_common_config(
        PPOConfig(),
        env_name,
        model_settings,
        rollout_fragment_length=training_settings["rollout_fragment_length"],
        seed=seed,
    )
    return config.training(
        gamma=training_settings["gamma"],
        lr=training_settings["learning_rate"],
        train_batch_size_per_learner=training_settings[
            "train_batch_size_per_learner"
        ],
        minibatch_size=training_settings["minibatch_size"],
        num_epochs=training_settings["num_epochs"],
        clip_param=training_settings["clip_param"],
        entropy_coeff=training_settings["entropy_coeff"],
    )
