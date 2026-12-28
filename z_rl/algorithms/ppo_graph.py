# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CUDA graph execution for feedforward PPO."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from z_rl.models import MLPModel, MoEModel
from z_rl.modules import MoE
from z_rl.storage import RolloutStorage
from z_rl.utils.cuda_graph import GraphedUpdate, graph_config, graph_state, make_capturable

if TYPE_CHECKING:
    from .ppo import PPO


def _can_cache_input(model: MLPModel) -> bool:
    # MoE routers and experts run after get_latent. Custom encoders may train between epochs.
    return type(model) is MLPModel or (
        type(model) is MoEModel and model.latent_spec is None and type(model.head) is MoE
    )


class PPOGraph(GraphedUpdate):
    """Capture the regular PPO update, reusing normalized inputs for BF16 MLPs and MoEs."""

    def __init__(self, ppo: PPO, use_fused_ppo_loss: bool) -> None:
        """Select the loss implementation before graph warmup."""
        super().__init__(self._step, state=self._state, config=self._config)
        self.ppo = ppo
        ppo.actor.distribution.capturable = True
        self.prepare_optimizer()
        self.use_fused_ppo_loss = use_fused_ppo_loss and self.can_reuse_inputs()
        self.compute_loss = self._forward_and_loss
        if self.use_fused_ppo_loss:
            # Resolve Normal KL dispatch before tracing the first update.
            normal = torch.distributions.Normal(0.0, 1.0)
            torch.distributions.kl_divergence(normal, normal)
            # The outer graph owns capture. Use PyTorch's RNG for Gaussian samples.
            self.compute_loss = torch.compile(
                self._forward_and_loss,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False, "fallback_random": True},
            )

    def _config(self) -> tuple:
        ppo = self.ppo
        return (
            ppo.num_learning_epochs, ppo.num_mini_batches, ppo.use_mixed_precision,
            ppo.entropy_coef, ppo.value_loss_coef, ppo.clip_param, ppo.max_grad_norm,
            ppo.use_clipped_value_loss, ppo.normalize_advantage_per_mini_batch,
            ppo.desired_kl, ppo.schedule,
            graph_config([ppo, ppo.actor, ppo.critic], [ppo.optimizer]),
        )

    def _state(self) -> list[torch.Tensor]:
        ppo = self.ppo
        storage = ppo.storage
        return [
            *graph_state([ppo.actor, ppo.critic], [ppo.optimizer]),
            *storage.observations.values(),
            storage.actions,
            storage.values,
            storage.returns,
            storage.actions_log_prob,
            *storage.distribution_params,
        ]

    def prepare_optimizer(self) -> None:
        """Make learning rates capturable at initialization and after checkpoint load."""
        ppo = self.ppo
        ppo.optimizer = make_capturable(ppo.optimizer)
        # Native Muon adjusts a Python float before rounding. Fused Adam(W) needs FP32.
        for opt in getattr(ppo.optimizer, "optimizers", [ppo.optimizer]):
            if isinstance(opt, getattr(torch.optim, "Muon", ())):
                for group in opt.param_groups:
                    group["lr"] = torch.tensor(ppo.learning_rate, device=ppo.device, dtype=torch.float64)
        self._lr_factor = ppo.optimizer.param_groups[0]["lr"].new_tensor(1.5)

    def adapt_learning_rate(self, kl: torch.Tensor) -> None:
        """Apply the adaptive KL schedule without synchronizing with the host."""
        ppo = self.ppo
        lr = ppo.optimizer.param_groups[0]["lr"]
        high = kl > ppo.desired_kl * 2.0
        low = (kl < ppo.desired_kl / 2.0) & (kl > 0.0)
        new_lr = torch.where(
            high,
            (lr / self._lr_factor).clamp_min(1e-5),
            torch.where(low, (lr * self._lr_factor).clamp_max(1e-2), lr),
        )
        for group in ppo.optimizer.param_groups:
            group["lr"].copy_(new_lr)

    def update(self) -> dict[str, torch.Tensor]:
        """Restore distribution and routing references that rollout forwards replace."""
        losses = self({"advantages": self.ppo.storage.advantages})
        self.ppo.actor.distribution._distribution = self._distribution
        for head, weights in self._gate_weights:
            head._last_gate_weights = weights
        return losses

    def _step(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.ppo.storage.advantages = inputs["advantages"]
        losses = self.ppo._updates()
        mean, std = self.ppo.actor.distribution.params
        self._distribution = torch.distributions.Normal(mean.detach(), std.detach())
        self._gate_weights = [
            (model.head, model.head.last_gate_weights.detach())
            for model in (self.ppo.actor, self.ppo.critic)
            if type(model.head) is MoE
        ]
        return losses

    def can_reuse_inputs(self) -> bool:
        """Share fixed inputs across epochs while recomputing trainable layers."""
        ppo = self.ppo
        return (
            ppo.use_mixed_precision
            and ppo.num_learning_epochs > 1
            and type(ppo.storage) is RolloutStorage
            and (not ppo._graph_cache_actor_input or _can_cache_input(ppo.actor))
            and _can_cache_input(ppo.critic)
            and not ppo._use_mirror_loss
            and not ppo.normalize_advantage_per_mini_batch
        )

    def prepare_batches(self) -> list:
        """Reuse augmented batches and fixed inputs, keeping observations for trainable encoders."""
        ppo = self.ppo
        batches = []
        for batch in ppo.storage.mini_batch_generator(ppo.num_mini_batches, 1):
            size = batch.observations.batch_size[0]
            if ppo._use_symmetry_augmentation:
                ppo.symmetry.augment_batch(batch, size)
            critic_input = ppo.critic.get_latent(batch.observations).bfloat16()
            actor_input = None
            if ppo._graph_cache_actor_input:
                actor_input = ppo.actor.get_latent(batch.observations).bfloat16()
                batch.observations = None
            batches.append((batch, size, actor_input, critic_input))
        return batches * ppo.num_learning_epochs

    def _forward_and_loss(self, inputs: tuple) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        batch, size, actor_input, critic_input = inputs
        if actor_input is None:
            self.ppo.forward_actor_for_update(batch)
        else:
            self.ppo.actor.forward_from_latent(actor_input, stochastic_output=True)
        values = self.ppo.critic.forward_from_latent(critic_input)
        return self.ppo._compute_loss_terms(batch, size, values)
