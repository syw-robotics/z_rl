# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Differentiable environment backed by a learned transition model."""

from typing import Protocol

import torch
from tensordict import TensorDict
from torch import Tensor, nn


class ModelEnvTask(Protocol):
    """Provide task-specific observations, rewards, and soft terminations."""

    def observations(self, state: Tensor, previous_action: Tensor, wm_context: Tensor, goal: Tensor, /) -> TensorDict: ...

    def evaluate(
        self,
        state: Tensor,
        goal: Tensor,
        action: Tensor,
        previous_action: Tensor,
        wm_context: Tensor,
        anchor_state: Tensor,
        /,
    ) -> tuple[TensorDict, Tensor, Tensor]: ...


class ModelEnv(nn.Module):
    """Advance an imagined state and compute the corresponding environment outputs."""

    def __init__(self, world_model: nn.Module, task: ModelEnvTask) -> None:
        super().__init__()
        self.world_model = world_model
        self.task = task

    def rollout_schedule(self, start: dict[str, Tensor], horizon: int) -> tuple[Tensor, Tensor]:
        """Return goals shaped [H+1, batch, ...] and boolean truncation flags shaped [H, batch].

        Override this method for non-frame goals or other truncation rules. The default
        advances ``start["frame"]`` up to the last clip frame and truncates at the clip or episode
        limit. It uses ``start["frame_end"]`` (exclusive) or ``task.num_frames``
        for the clip limit, and ``start["episode_step"]`` with ``task.max_episode_length``
        for the episode limit.
        """
        frame = start["frame"]
        end = start["frame_end"] if "frame_end" in start else getattr(self.task, "num_frames")
        offsets = torch.arange(horizon + 1, device=frame.device)[:, None]
        frames = (frame + offsets).clamp_max(end - 1)
        truncated = (frames[:-1] >= end - 1) | (
            start["episode_step"] + offsets[1:] >= getattr(self.task, "max_episode_length")
        )
        return frames, truncated

    def observations(self, state: Tensor, previous_action: Tensor, wm_context: Tensor, goal: Tensor) -> TensorDict:
        """Build the initial observations for an imagined rollout."""
        obs = self.task.observations(state, previous_action, wm_context, goal)
        return self._prepare_observations(obs, wm_context)

    def step(
        self, state: Tensor, action: Tensor, goal: Tensor, previous_action: Tensor, wm_context: Tensor
    ) -> tuple[Tensor, TensorDict, Tensor, Tensor]:
        """Return next state, next observations, reward, and soft termination."""
        next_state = self.world_model.step(state, action, wm_context)
        obs, reward, done = self.task.evaluate(next_state, goal, action, previous_action, wm_context, state)
        return next_state, self._prepare_observations(obs, wm_context), reward, done

    def _prepare_observations(self, obs: TensorDict, wm_context: Tensor) -> TensorDict:
        add_noise = getattr(self.task, "add_noise", None)
        return (add_noise(obs) if add_noise is not None else obs).set("wm_context", wm_context)
