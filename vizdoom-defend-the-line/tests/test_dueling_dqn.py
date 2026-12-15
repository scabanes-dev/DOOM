import unittest

import numpy as np
import torch

from src.agents.dueling_dqn import DuelingDQNAgent
from src.networks import DuelingDQNNetwork


class DuelingDQNTests(unittest.TestCase):
    def test_q_values_have_value_stream_as_their_action_mean(self) -> None:
        network = DuelingDQNNetwork(input_channels=4, n_actions=3)
        states = torch.randint(0, 256, (2, 4, 84, 84), dtype=torch.uint8)

        q_values = network(states)
        features = network.features(states.float().div(255.0))
        state_values = network.value_stream(features)

        self.assertEqual(q_values.shape, (2, 3))
        torch.testing.assert_close(
            q_values.mean(dim=1, keepdim=True),
            state_values,
        )

    def test_agent_can_update_from_replay_samples(self) -> None:
        agent = DuelingDQNAgent(
            q_net=DuelingDQNNetwork(input_channels=4, n_actions=2),
            n_actions=2,
            observation_shape=(4, 84, 84),
            buffer_size=4,
            batch_size=2,
            learning_starts=2,
            target_update_freq=2,
            seed=1,
            device="cpu",
        )
        state = np.zeros((4, 84, 84), dtype=np.uint8)
        next_state = np.full((4, 84, 84), 255, dtype=np.uint8)
        agent.buffer.store(state, 0, 1.0, next_state, False)
        agent.buffer.store(next_state, 1, 0.0, state, True)

        loss = agent.update()

        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
