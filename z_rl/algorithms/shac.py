"""Short-horizon actor-critic through learned, frozen dynamics."""

from __future__ import annotations

import torch
from collections.abc import Iterator
from contextlib import contextmanager
from tensordict import TensorDict
from torch import Tensor, nn
from typing import Any

from z_rl.algorithms.rollout import rollout
from z_rl.env import DifferentiableEnv
from z_rl.utils.cuda_graph import clip_grad_norm
from z_rl.utils.opt import build_optimizer


@contextmanager
def freeze_modules(*modules: nn.Module) -> Iterator[None]:
    parameters = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    for parameter, _ in parameters:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, enabled in parameters:
            parameter.requires_grad_(enabled)


class SHAC:
    """Short-horizon actor-critic through learned, frozen dynamics.

    Advances policy and dynamics sequentially, then evaluates all imagined transitions
    together via ``env.evaluate``. World-model updates do not happen here.

    Reference:
        - SHAC: https://arxiv.org/abs/2204.07137
        - SuperMimic: https://arxiv.org/pdf/2610.28480
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        env: DifferentiableEnv,
        horizon: int = 32,
        gamma: float = 0.99,
        lam: float = 0.95,
        actor_learning_rate: float = 2e-4,
        critic_learning_rate: float = 2e-4,
        critic_epochs: int = 5,
        critic_minibatches: int = 4,
        max_grad_norm: float = 1.0,
        max_grad_value: float | None = 0.1,
        use_muon: bool = False,  # Legacy override for optimizer="muon_adamw".
        optimizer: str = "adam",
        actor_weight_decay: float = 0.0,
        *,
        use_mixed_precision: bool = True,
    ) -> None:
        self.actor, self.critic = actor, critic
        self.env = env
        self.horizon, self.gamma, self.lam = horizon, gamma, lam
        self.critic_epochs, self.critic_minibatches = critic_epochs, critic_minibatches
        self.max_grad_norm, self.max_grad_value = max_grad_norm, max_grad_value
        self.use_mixed_precision = use_mixed_precision

        self.actor_optimizer = build_optimizer(
            [actor],
            learning_rate=actor_learning_rate,
            optimizer=optimizer,
            use_muon=use_muon,
            weight_decay=actor_weight_decay,
            muon_adamw_weight_decay=0.0,
        )
        self.critic_optimizer = build_optimizer(
            [critic],
            learning_rate=critic_learning_rate,
            optimizer=optimizer,
            use_muon=use_muon,
            weight_decay=0.0,
            muon_adamw_weight_decay=0.0,
        )
        for group in self.actor_optimizer.param_groups:
            if "betas" in group:
                group["betas"] = (0.9, 0.95)
        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate
        self.learning_rate = actor_learning_rate

        # Compile only the hot inner step and batched evaluation, leaving scheduling outside.
        self._evaluate = torch.compile(env.evaluate)

    def capture_config(self) -> tuple[Any, ...]:
        """CUDA graph capture configuration."""
        return (
            self.horizon,
            self.gamma,
            self.lam,
            self.critic_epochs,
            self.critic_minibatches,
            self.max_grad_norm,
            self.max_grad_value,
            self.use_mixed_precision,
        )

    def _autocast(self, device: torch.device) -> torch.autocast:
        """Autocast the computation to the appropriate device and dtype."""
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.use_mixed_precision)

    def update(self, start: dict[str, Tensor]) -> dict[str, Tensor]:
        """Maximize the bootstrapped return, then fit V on the same rollout."""
        device = start["state"].device
        with freeze_modules(self.env, self.critic):
            with self._autocast(device):
                traj = rollout(self.env, self.actor, start, self.horizon, compile_step=True)
                obs, rewards, dones = self._evaluate(traj)
                rows = torch.arange(traj.lengths.size(0), device=device)
                bootstrap = self.critic(obs[traj.lengths, rows]).squeeze(-1)
            rewards, dones = rewards.float(), dones.float()
            objective, survival = self._compute_objective(
                rewards, dones, traj.truncated, bootstrap.float(), traj.lengths
            )
            metrics = self._update_actor(objective)

        steps = torch.arange(1, self.horizon + 1, device=device)[:, None]
        metrics["critic"] = self._update_critic(obs, rewards, dones, traj.truncated, steps <= traj.lengths)
        metrics["imagined_reward"] = rewards.detach().mean()
        metrics["survival"] = survival.detach().mean()
        return metrics

    def _compute_objective(
        self, rewards: Tensor, dones: Tensor, truncated: Tensor, bootstrap: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute SHAC policy gradient objective and survival probability."""
        survival = torch.ones_like(bootstrap)
        final_survival = torch.zeros_like(bootstrap)
        objective = torch.zeros_like(bootstrap)
        for t in range(self.horizon):
            objective = objective + self.gamma**t * survival * rewards[t]
            survival = survival * (1 - dones[t])
            # Bootstrap exactly once for each sample, including early clip endings.
            reached_end = lengths == t + 1
            objective = objective + self.gamma ** (t + 1) * survival * reached_end * bootstrap
            final_survival = torch.where(reached_end, survival, final_survival)
            survival = survival * (~truncated[t])
        return objective, final_survival

    def _update_actor(self, objective: Tensor) -> dict[str, Tensor]:
        """Update the actor."""
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss = -objective.mean()
        actor_loss.backward()
        grad_norm = clip_grad_norm(self.actor.parameters(), self.max_grad_norm)
        if self.max_grad_value is not None:
            nn.utils.clip_grad_value_(self.actor.parameters(), self.max_grad_value)
        self.actor_optimizer.step()
        return dict(actor=actor_loss.detach(), actor_grad_norm=grad_norm.detach())

    def _update_critic(
        self, obs: TensorDict, rewards: Tensor, dones: Tensor, truncated: Tensor, valid_mask: Tensor
    ) -> Tensor:
        """Compute TD(lambda) targets from the imagined trajectory and update the critic."""
        with torch.no_grad():
            with self._autocast(rewards.device):
                values = self.critic(obs[1:].flatten(0, 1)).reshape_as(rewards).float()

            targets = torch.empty_like(rewards)
            target = values[-1]
            for t in reversed(range(rewards.size(0))):
                bootstrap = torch.lerp(values[t], target, self.lam)
                # Timeouts bootstrap from the pre-reset observation. Failures discard even a NaN value.
                bootstrap = torch.where(truncated[t], values[t], bootstrap)
                bootstrap = torch.where(dones[t] == 1, 0.0, bootstrap)
                target = rewards[t] + self.gamma * (1 - dones[t]) * bootstrap
                targets[t] = target

        obs_flat = obs[:-1].detach().flatten(0, 1)
        targets = targets.flatten()

        # The first time step is always valid. Keep every minibatch nonempty
        # while padding each split to a shape that CUDA Graph can replay.
        minibatches = min(self.critic_minibatches, valid_mask.shape[1])
        valid = valid_mask.flatten()
        padded_batch_size = (valid.numel() + minibatches - 1) // minibatches
        slot_offsets = torch.arange(padded_batch_size, device=valid.device)
        valid_count = valid.sum()
        base_mb_size, extra_samples = valid_count // minibatches, valid_count % minibatches
        critic_loss = targets.new_zeros(())
        for _ in range(self.critic_epochs):
            permutation = (torch.rand(valid.shape, device=valid.device) + (~valid) * 2).argsort()
            for i in range(minibatches):
                mb_size = base_mb_size + (i < extra_samples)
                mb_start = base_mb_size * i + extra_samples.clamp_max(i)
                indices = permutation[(mb_start + slot_offsets).clamp_max(valid.numel() - 1)]
                with self._autocast(targets.device):
                    prediction = self.critic(obs_flat[indices]).squeeze(-1)
                error = (prediction.float() - targets[indices]).square()
                critic_loss = (error * (slot_offsets < mb_size)).sum() / mb_size
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                clip_grad_norm(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
        return critic_loss.detach()
