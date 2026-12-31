# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Functional environment for differentiable policy rollouts."""

from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from tensordict import TensorDict
from torch import Tensor, nn
from typing import NamedTuple


class Trajectory(NamedTuple):
    """Time-major batch. States, commands and actions include the initial sample.

    actions[0] is the action before the window. anchors[t] is the actual input
    state of transition t, held at the last valid input for truncated rows.
    """

    states: Tensor
    actions: Tensor
    context: Tensor
    commands: Tensor | TensorDict
    truncated: Tensor
    lengths: Tensor

    @property
    def anchors(self) -> Tensor:
        """Gather pre-step states only for tasks that also need anchors on padded rows."""
        steps = torch.arange(self.truncated.size(0), device=self.states.device)[:, None]
        rows = torch.arange(self.lengths.size(0), device=self.states.device)
        return self.states[steps.clamp_max(self.lengths - 1), rows]


class DifferentiableEnv(nn.Module, ABC):
    """Task computations shared by simulator and learned dynamics."""

    def __init__(self, dynamics: nn.Module | None = None) -> None:
        """Bind dynamics now, or let the world-model runner attach its trained module."""
        super().__init__()
        self.dynamics = dynamics

    @abstractmethod
    def prepare(self, start: dict[str, Tensor], horizon: int) -> tuple[TensorDict, Tensor | TensorDict, Tensor]:
        """Return initial actor observations, H+1 commands and H boolean truncation flags."""

    def control(self, action: Tensor, command: Tensor | TensorDict) -> Tensor:
        """Convert a policy action to the dynamics input."""
        return action

    def step(self, state: Tensor, action: Tensor, command: Tensor | TensorDict, context: Tensor) -> Tensor:
        """Advance one control period without mutating the input state."""
        return self.dynamics.step(state, self.control(action, command), context)

    @abstractmethod
    def observe(
        self, state: Tensor, action: Tensor, command: Tensor | TensorDict, context: Tensor, obs: TensorDict
    ) -> TensorDict:
        """Return actor inputs for the new state, advancing history if needed."""

    @abstractmethod
    def evaluate(self, trajectory: Trajectory) -> tuple[TensorDict, Tensor, Tensor]:
        """Return H+1 critic observations, H rewards and H termination probabilities."""
