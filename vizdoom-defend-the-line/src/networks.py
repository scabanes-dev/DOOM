from typing import Sequence

import torch
from torch import nn


DEFAULT_CONV_FILTERS = ((32, 8, 4), (64, 4, 2), (64, 3, 1))
DEFAULT_HEAD_SIZE = 512


def _build_features(
    input_channels: int,
    input_shape: tuple[int, ...] | None,
    conv_filters: Sequence[tuple[int, int, int]],
) -> tuple[nn.Sequential, int]:
    if not conv_filters:
        raise ValueError("conv_filters must contain at least one layer")
    if input_shape is None:
        height, width = 84, 84
    else:
        if len(input_shape) != 3 or input_shape[0] != input_channels:
            raise ValueError("input_shape must be (input_channels, height, width)")
        height, width = input_shape[-2:]

    layers: list[nn.Module] = []
    current_channels = input_channels
    for channels, kernel, stride in conv_filters:
        if channels < 1 or kernel < 1 or stride < 1:
            raise ValueError("convolution channels, kernels, and strides must be positive")
        height = (height - kernel) // stride + 1
        width = (width - kernel) // stride + 1
        if height < 1 or width < 1:
            raise ValueError("convolution architecture collapses the image dimensions")
        layers.extend(
            (
                nn.Conv2d(current_channels, channels, kernel_size=kernel, stride=stride),
                nn.ReLU(),
            )
        )
        current_channels = channels
    layers.append(nn.Flatten())
    return nn.Sequential(*layers), current_channels * height * width


class DQNNetwork(nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_actions: int,
        *,
        input_shape: tuple[int, ...] | None = None,
        conv_filters: Sequence[tuple[int, int, int]] = DEFAULT_CONV_FILTERS,
        head_size: int = DEFAULT_HEAD_SIZE,
    ) -> None:
        super().__init__()
        if head_size < 1:
            raise ValueError("head_size must be positive")
        self.features, feature_size = _build_features(
            input_channels,
            input_shape,
            conv_filters,
        )
        self.value = nn.Sequential(
            nn.Linear(feature_size, head_size),
            nn.ReLU(),
            nn.Linear(head_size, n_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        states = states.float().div(255.0)
        return self.value(self.features(states))


class DuelingDQNNetwork(nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_actions: int,
        *,
        input_shape: tuple[int, ...] | None = None,
        conv_filters: Sequence[tuple[int, int, int]] = DEFAULT_CONV_FILTERS,
        head_size: int = DEFAULT_HEAD_SIZE,
    ) -> None:
        super().__init__()
        if head_size < 1:
            raise ValueError("head_size must be positive")
        self.features, feature_size = _build_features(
            input_channels,
            input_shape,
            conv_filters,
        )
        self.value_stream = nn.Sequential(
            nn.Linear(feature_size, head_size),
            nn.ReLU(),
            nn.Linear(head_size, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(feature_size, head_size),
            nn.ReLU(),
            nn.Linear(head_size, n_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        features = self.features(states.float().div(255.0))
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)