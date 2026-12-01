from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

import vizdoom.gymnasium_wrapper


ENV_ID = "VizdoomDefendLine-v1"
FRAME_SKIP = 4
IMAGE_SIZE = 84
FRAME_STACK = 4


class ScreenStack(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        image_size: int = IMAGE_SIZE,
        frame_stack: int = FRAME_STACK,
    ) -> None:
        super().__init__(env)
        self.image_size = image_size
        self.frame_stack = frame_stack
        self.frames: deque[np.ndarray] = deque(maxlen=frame_stack)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(frame_stack, image_size, image_size),
            dtype=np.uint8,
        )

    def _to_gray_frame(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        screen = observation["screen"]
        if screen.ndim == 3 and screen.shape[-1] == 1:
            screen = screen[..., 0]
        image = Image.fromarray(screen).convert("L")
        image = image.resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.BILINEAR,
        )
        return np.asarray(image, dtype=np.uint8).copy()

    def _stacked_observation(self) -> np.ndarray:
        return np.stack(self.frames, axis=0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        observation, info = self.env.reset(seed=seed, options=options)
        frame = self._to_gray_frame(observation)
        self.frames.clear()
        self.frames.extend(frame.copy() for _ in range(self.frame_stack))
        return self._stacked_observation(), info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(self._to_gray_frame(observation))
        return (
            self._stacked_observation(),
            reward,
            terminated,
            truncated,
            info,
        )


def make_env(render_mode: str | None = None) -> ScreenStack:
    env = gym.make(
        ENV_ID,
        frame_skip=FRAME_SKIP,
        max_buttons_pressed=3,
        render_mode=render_mode,
    )
    return ScreenStack(env)