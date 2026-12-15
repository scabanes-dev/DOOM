from typing import Any

from src.agents.rllib_common import apply_common_config


def build_rainbow_config(
    env_name: str,
    model_settings: dict[str, Any],
    training_settings: dict[str, Any],
    seed: int,
) -> Any:
    from ray.rllib.algorithms.dqn import DQNConfig

    config = apply_common_config(
        DQNConfig(),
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
        num_steps_sampled_before_learning_starts=training_settings[
            "learning_starts"
        ],
        target_network_update_freq=training_settings[
            "target_network_update_freq"
        ],
        double_q=True,
        dueling=True,
        n_step=training_settings["n_step"],
        noisy=True,
        num_atoms=training_settings["num_atoms"],
        v_min=training_settings["v_min"],
        v_max=training_settings["v_max"],
        epsilon=0.0,
        replay_buffer_config={
            "type": "PrioritizedEpisodeReplayBuffer",
            "capacity": training_settings["replay_buffer_capacity"],
            "alpha": training_settings["prioritized_replay_alpha"],
            "beta": training_settings["prioritized_replay_beta"],
        },
    )
