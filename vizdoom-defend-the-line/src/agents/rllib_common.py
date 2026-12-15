from typing import Any


def apply_common_config(
    config: Any,
    env_name: str,
    model_settings: dict[str, Any],
    rollout_fragment_length: int,
    seed: int,
) -> Any:
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

    model_config = DefaultModelConfig(
        conv_filters=[tuple(layer) for layer in model_settings["conv_filters"]],
        conv_activation=model_settings.get("conv_activation", "relu"),
        head_fcnet_hiddens=model_settings.get("head_fcnet_hiddens", [512]),
        head_fcnet_activation=model_settings.get("head_fcnet_activation", "relu"),
    )
    return (
        config.environment(env=env_name)
        .framework("torch")
        .env_runners(
            num_env_runners=0,
            rollout_fragment_length=rollout_fragment_length,
        )
        .rl_module(model_config=model_config)
        .learners(num_learners=0, num_gpus_per_learner=1)
        .debugging(seed=seed)
    )
