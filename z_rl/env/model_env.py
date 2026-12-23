# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task interface for differentiable rollouts through a learned world model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor, nn


class ModelEnvTask(nn.Module, ABC):
    """Abstract base class for differentiable imagination tasks."""

    num_joints: int
    context_dim: int
    max_episode_length: int
    num_frames: int
    metadata: dict[str, Any] = {}

    def capture_config(self) -> tuple[Any, ...]:
        """Return Python-side configuration tracked by CUDA Graph capture."""
        return (
            getattr(self, "num_joints", None),
            getattr(self, "context_dim", None),
            getattr(self, "max_episode_length", None),
        )

    def rollout_schedule(self, start: dict[str, Tensor], horizon: int) -> tuple[Tensor, Tensor]:
        """Return commands shaped [H+1, batch, ...] and boolean truncation flags shaped [H, batch].

        ``truncated[t]`` marks that the rollout ends after transition ``t``.
        Override this method for non-frame commands or custom truncation rules. The default
        advances ``start["frame"]`` up to the last clip frame and truncates at the clip or episode
        limit. It uses ``start["frame_end"]`` (exclusive) or ``self.num_frames`` for the clip limit,
        and ``start["episode_step"]`` with ``self.max_episode_length`` for the episode limit.
        """
        frame = start["frame"]
        end = start["frame_end"] if "frame_end" in start else self.num_frames
        offsets = torch.arange(horizon + 1, device=frame.device)[:, None]
        frames = (frame + offsets).clamp_max(end - 1)
        truncated = (frames[:-1] >= end - 1) | (start["episode_step"] + offsets[1:] >= self.max_episode_length)
        return frames, truncated

    @abstractmethod
    def prepare_rollout(self, start: dict[str, Tensor], commands: Tensor) -> tuple[TensorDict, Tensor]:
        """Return the initial actor observations and H+1 policy goals."""
        raise NotImplementedError

    @abstractmethod
    def dynamics_action(self, action: Tensor, goal: Tensor) -> Tensor:
        """Map an actor action to the action expected by the dynamics model."""
        raise NotImplementedError

    @abstractmethod
    def next_policy_observations(
        self,
        obs: TensorDict,
        state: Tensor,
        action: Tensor,
        wm_context: Tensor,
        goal: Tensor,
        policy_goal: Tensor,
    ) -> TensorDict:
        """Build the next actor observations from the previous step."""
        raise NotImplementedError

    @abstractmethod
    def evaluate_rollout(
        self,
        states: Tensor,
        anchors: Tensor,
        actions: Tensor,
        wm_context: Tensor,
        commands: Tensor,
        policy_goals: Tensor,
    ) -> tuple[TensorDict, Tensor, Tensor]:
        """Return H+1 critic observations, H rewards, and H soft done flags."""
        raise NotImplementedError
