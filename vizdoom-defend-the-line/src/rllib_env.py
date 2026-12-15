from collections.abc import Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env_wrapper import make_env


RLLIB_ENV_NAME = "VizdoomDefendLineRLlib-v1"


class ChannelLastObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        shape = self.observation_space.shape
        if shape is None or len(shape) != 3:
            raise ValueError(
                "RLlib observations must have shape (channels, height, width)"
            )

        channels, height, width = shape
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(height, width, channels),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        channel_last = np.moveaxis(observation, 0, -1)
        return channel_last.astype(np.float32) / 255.0


def make_rllib_env(env_config: Mapping | None = None) -> gym.Env:
    render_mode = env_config.get("render_mode") if env_config is not None else None
    return ChannelLastObservation(make_env(render_mode=render_mode))


def register_rllib_env() -> None:
    from ray.tune.registry import register_env

    register_env(RLLIB_ENV_NAME, make_rllib_env)
