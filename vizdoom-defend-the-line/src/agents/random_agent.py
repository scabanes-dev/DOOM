import gymnasium as gym


class RandomAgent:
    def __init__(self, action_space: gym.Space) -> None:
        self.action_space = action_space

    def act(self) -> int:
        return int(self.action_space.sample())