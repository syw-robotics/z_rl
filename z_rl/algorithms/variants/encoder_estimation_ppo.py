# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO variant that fits leading actor latent entries to privileged observation terms."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from z_rl.storage import RolloutStorage
from z_rl.utils import resolve_target_obs_term_selector

from ..ppo import PPO


class EncoderEstimationPPO(PPO):
    """PPO with an auxiliary MSE loss on the leading entries of the actor latent."""

    _supports_cuda_graph = True
    # Keep observations for the privileged targets and recompute the trainable encoder on every mini-batch.
    _graph_cache_actor_input = False

    def __init__(
        self,
        *args,
        target_obs_group_name: str = "critic",
        target_obs_term_names: Sequence[str] = ("base_lin_vel",),
        estimation_loss_coef: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_obs_group_name = target_obs_group_name
        self.estimation_loss_coef = estimation_loss_coef

        actor = self._raw_actor
        self.target_obs_selector = resolve_target_obs_term_selector(
            target_obs_group_name,
            target_obs_term_names,
            actor.obs_group_time_slice_map,
            actor.obs_format,
        )
        if int(actor.latent_dim) < self.target_obs_selector.dim:
            raise ValueError(f"Actor latent_dim ({actor.latent_dim}) < target_dim ({self.target_obs_selector.dim}).")

    def capture_config(self) -> tuple[float]:
        """Recapture the update when the auxiliary loss weight changes."""
        return (self.estimation_loss_coef,)

    def _compute_loss_terms(
        self, minibatch: RolloutStorage.Batch, original_batch_size: int, values: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        opt_losses, non_opt_losses = super()._compute_loss_terms(minibatch, original_batch_size, values)
        target = self.target_obs_selector.select(minibatch.observations[self.target_obs_group_name])
        pred = self.actor_forward_context["latent"][..., : self.target_obs_selector.dim]
        opt_losses["estimation_loss"] = F.mse_loss(pred, target)
        return opt_losses, non_opt_losses
