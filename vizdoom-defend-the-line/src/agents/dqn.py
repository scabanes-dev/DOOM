from copy import deepcopy

import numpy as np
import torch
from torch import nn

from src.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        q_net: nn.Module,
        n_actions: int,
        observation_shape: tuple[int, ...],
        buffer_size: int = 5_000,
        batch_size: int = 128,
        learning_starts: int = 1_000,
        target_update_freq: int = 1_000,
        gamma: float = 0.99,
        learning_rate: float = 1e-4,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 40_000,
        seed: int = 0,
        device: str | None = None,
    ) -> None:
        if n_actions < 1:
            raise ValueError("n_actions must be at least 1")
        if batch_size < 1 or buffer_size < batch_size:
            raise ValueError("buffer_size must be at least batch_size >= 1")
        if learning_starts < batch_size:
            raise ValueError("learning_starts must be at least batch_size")
        if target_update_freq < 1 or epsilon_decay_steps < 1:
            raise ValueError("update frequency and epsilon decay must be positive")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
            raise ValueError("epsilon values must satisfy 0 <= end <= start <= 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        torch.manual_seed(seed)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.q_net = q_net.to(self.device)
        self.target_net = deepcopy(self.q_net).to(self.device)
        self.target_net.eval()
        self.n_actions = n_actions
        self.observation_shape = observation_shape
        self.buffer = ReplayBuffer(buffer_size, observation_shape, seed=seed)
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_update_freq = target_update_freq
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.loss_function = nn.MSELoss()

    def epsilon(self, step: int) -> float:
        progress = min(max(step, 0) / self.epsilon_decay_steps, 1.0)
        return self.epsilon_start + progress * (
            self.epsilon_end - self.epsilon_start
        )

    def choose_action(self, state: np.ndarray, epsilon: float) -> int:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.uint8,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.q_net(state_tensor).argmax(dim=1).item())

    def update(self) -> float | None:
        if len(self.buffer) < self.learning_starts:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size
        )
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device,
        )
        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device,
        )
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(
            dones,
            dtype=torch.float32,
            device=self.device,
        )

        # La red devuelve Q para todas las acciones; seleccionamos la ejecutada.
        q = self.q_net(states)  # (batch, n_actions)
        idx = actions.unsqueeze(1)  # (batch,) -> (batch, 1)
        sel = q.gather(1, idx)  # Q de la acción indicada en cada fila
        q_values = sel.squeeze(1)  # (batch, 1) -> (batch,)

        with torch.no_grad():
            q2 = self.target_net(next_states)
            next_q = q2.max(dim=1)[0]
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_function(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(self.q_net.parameters(), 100.0)
        self.optimizer.step()
        return float(loss.item())

    def sync_target_network(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())
