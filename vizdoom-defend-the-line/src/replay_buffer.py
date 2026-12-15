from typing import NamedTuple

import numpy as np


class TransitionBatch(NamedTuple):
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        observation_shape: tuple[int, ...],
        seed: int = 0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.states = np.empty((capacity, *observation_shape), dtype=np.uint8)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        if state.shape != self.states.shape[1:]:
            raise ValueError(
                f"expected state shape {self.states.shape[1:]}, got {state.shape}"
            )
        if next_state.shape != self.states.shape[1:]:
            raise ValueError(
                f"expected next_state shape {self.states.shape[1:]}, "
                f"got {next_state.shape}"
            )

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = done
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> TransitionBatch:
        if batch_size < 1 or batch_size > self.size:
            raise ValueError(f"batch_size must be between 1 and {self.size}")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return TransitionBatch(
            states=self.states[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_states=self.next_states[indices],
            dones=self.dones[indices],
        )