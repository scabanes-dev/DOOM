import importlib.util
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from scripts.train_rllib import _sampled_steps, load_config
from src.rllib_env import ChannelLastObservation


class ImageEnv(gym.Env):
    observation_space = spaces.Box(
        low=0,
        high=255,
        shape=(2, 3, 4),
        dtype=np.uint8,
    )
    action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        observation = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        return observation, {}

    def step(self, action):
        observation = np.zeros((2, 3, 4), dtype=np.uint8)
        return observation, 0.0, False, False, {}


class RLLibIntegrationTests(unittest.TestCase):
    def test_project_configs_validate_without_importing_ray(self) -> None:
        project_root = Path(__file__).resolve().parents[1]

        ppo_config = load_config(project_root / "configs" / "ppo.yaml", "ppo")
        rainbow_config = load_config(
            project_root / "configs" / "rainbow.yaml",
            "rainbow",
        )
        ppo_final_config = load_config(
            project_root / "configs" / "ppo_final_tuned_50k.yaml",
            "ppo",
        )
        rainbow_final_config = load_config(
            project_root / "configs" / "rainbow_final_tuned_50k.yaml",
            "rainbow",
        )

        self.assertEqual(ppo_config["training"]["rollout_fragment_length"], 128)
        self.assertEqual(rainbow_config["training"]["rollout_fragment_length"], 4)
        self.assertEqual(ppo_final_config["steps"], 50000)
        self.assertEqual(ppo_final_config["training"]["learning_rate"], 0.0005)
        self.assertEqual(ppo_final_config["training"]["gamma"], 0.90)
        self.assertEqual(rainbow_final_config["steps"], 50000)
        self.assertEqual(rainbow_final_config["training"]["learning_rate"], 0.00005)
        self.assertEqual(rainbow_final_config["training"]["gamma"], 0.999)

    @unittest.skipUnless(
        importlib.util.find_spec("ray") is not None,
        "Ray RLlib is an optional dependency",
    )
    def test_rllib_learners_request_one_local_gpu(self) -> None:
        from src.agents.ppo_rllib import build_ppo_config
        from src.agents.rainbow_rllib import build_rainbow_config

        project_root = Path(__file__).resolve().parents[1]
        for algorithm, builder in (
            ("ppo", build_ppo_config),
            ("rainbow", build_rainbow_config),
        ):
            with self.subTest(algorithm=algorithm):
                config = load_config(
                    project_root / "configs" / f"{algorithm}.yaml",
                    algorithm,
                )
                rllib_config = builder(
                    "test-env",
                    config["model"],
                    config["training"],
                    seed=0,
                )

                self.assertEqual(rllib_config.num_learners, 0)
                self.assertEqual(rllib_config.num_gpus_per_learner, 1)

    def test_observation_wrapper_moves_channels_to_the_last_axis(self) -> None:
        wrapped_env = ChannelLastObservation(ImageEnv())
        observation, _ = wrapped_env.reset()

        self.assertEqual(observation.shape, (3, 4, 2))
        self.assertEqual(wrapped_env.observation_space.shape, (3, 4, 2))
        self.assertEqual(observation.dtype, np.float32)
        self.assertTrue(wrapped_env.observation_space.contains(observation))
        np.testing.assert_array_equal(
            observation,
            np.arange(24, dtype=np.float32).reshape(2, 3, 4).transpose(1, 2, 0)
            / 255.0,
        )

    def test_sampled_steps_reads_lifetime_counter_from_env_runners(self) -> None:
        self.assertEqual(
            _sampled_steps(
                {"env_runners": {"num_env_steps_sampled_lifetime": 123}}
            ),
            123,
        )

    def test_sampled_steps_fails_explicitly_when_counter_is_missing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "sampled environment-step"):
            _sampled_steps({"env_runners": {}})


if __name__ == "__main__":
    unittest.main()
