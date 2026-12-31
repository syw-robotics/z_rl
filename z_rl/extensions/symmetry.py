# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Mapping, Sequence
from math import prod

from z_rl.env import VecEnv
from z_rl.models import MLPModel
from z_rl.models.composition.adapters import GroupObsLatentAdapter, ObsLatentAdapter
from z_rl.modules import EmpiricalNormalization, GaussianDistribution, MLP
from z_rl.storage import RolloutStorage
from z_rl.utils import ObsSelector


class TensorMirrorSpec(nn.Module):
    """Compiled signed permutation for a flat tensor's last dimension."""

    def __init__(
        self,
        index: Sequence[int] | torch.Tensor,
        sign: Sequence[float] | torch.Tensor | None = None,
        *,
        name: str = "tensor",
    ) -> None:
        super().__init__()
        index_tensor = torch.as_tensor(index, dtype=torch.long).flatten().detach().cpu()
        sign_tensor = (
            torch.ones_like(index_tensor, dtype=torch.float32)
            if sign is None
            else torch.as_tensor(sign, dtype=torch.float32).flatten().detach().cpu()
        )
        self.name = name
        self._validate(index_tensor, sign_tensor)
        self.register_buffer("index", index_tensor)
        self.register_buffer("sign", sign_tensor)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        mirrored = tensor.index_select(-1, self.index)
        if mirrored.dtype == self.sign.dtype:
            return mirrored.mul_(self.sign)
        return mirrored * self.sign

    def __len__(self) -> int:
        return self.index.numel()

    def select(self, selector: ObsSelector) -> TensorMirrorSpec:
        """Restrict a reflection to a closed subset, in the selector's feature order."""
        ids = torch.arange(len(self), device=self.index.device)[selector.meta]
        local = torch.full_like(self.index, -1)
        local[ids] = torch.arange(len(ids), device=ids.device)
        index = local[self.index[ids]]
        if (index < 0).any():
            raise ValueError(f"Selected features of '{self.name}' are not closed under reflection.")
        return TensorMirrorSpec(index, self.sign[ids], name=self.name)

    def repeat(self, count: int, *, name: str | None = None) -> TensorMirrorSpec:
        return TensorMirrorSpec.cat([self] * count, name=name or f"{self.name} x {count}")

    @staticmethod
    def cat(specs: Sequence[TensorMirrorSpec], *, name: str = "concatenated") -> TensorMirrorSpec:
        indices = []
        signs = []
        offset = 0
        for spec in specs:
            indices.append(spec.index.cpu() + offset)
            signs.append(spec.sign.cpu())
            offset += len(spec)
        return TensorMirrorSpec(torch.cat(indices), torch.cat(signs), name=name)

    def _validate(self, index: torch.Tensor, sign: torch.Tensor) -> None:
        if index.shape != sign.shape:
            raise ValueError(
                f"Mirror spec '{self.name}' index/sign must have equal length; got {index.numel()} and {sign.numel()}."
            )
        expected = torch.arange(index.numel())
        if not torch.equal(torch.sort(index).values, expected):
            raise ValueError(f"Mirror spec '{self.name}' index must be a permutation of [0, {index.numel()}).")
        # Reflection is an involution: applying both the permutation and its signs twice must recover the input.
        if not torch.equal(index[index], expected):
            raise ValueError(f"Mirror spec '{self.name}' permutation is not an involution.")
        if not torch.allclose(sign * sign[index], torch.ones_like(sign)):
            raise ValueError(f"Mirror spec '{self.name}' signs do not form an involution.")


def augment_mirrored_tensor(tensor: torch.Tensor, spec: TensorMirrorSpec) -> torch.Tensor:
    """Append one mirrored copy of ``tensor`` along the batch dimension."""
    return torch.cat((tensor, spec(tensor)), dim=0)


def build_obs_group_mirror_spec(
    obs_format: Mapping[str, Mapping[str, tuple[int, ...]]],
    group_name: str,
    term_specs: Mapping[str, TensorMirrorSpec],
    *,
    time_major: bool,
) -> TensorMirrorSpec:
    """Expand per-frame term specs into a flattened observation-group spec."""
    term_formats = obs_format[group_name]
    missing = set(term_formats) - set(term_specs)
    if missing:
        raise ValueError(f"Observation group '{group_name}' is missing symmetry for terms: {sorted(missing)}.")

    resolved_specs = []
    histories = []
    for term_name, term_format in term_formats.items():
        history_length = max(int(term_format[0]), 1)
        frame_dim = prod(term_format[1:])
        term_spec = term_specs[term_name]
        if len(term_spec) != frame_dim:
            raise ValueError(
                f"Observation term '{group_name}/{term_name}' symmetry width {len(term_spec)} "
                f"does not match frame width {frame_dim}."
            )
        resolved_specs.append(term_spec)
        histories.append(history_length)

    if time_major:
        if len(set(histories)) != 1:
            raise ValueError(
                f"Time-major observation group '{group_name}' requires a common history length; got {histories}."
            )
        # A full frame is concatenated first, then repeated for every history step.
        frame_spec = TensorMirrorSpec.cat(resolved_specs, name=f"{group_name}:frame")
        return frame_spec.repeat(histories[0], name=group_name)
    expanded = [spec.repeat(history) for spec, history in zip(resolved_specs, histories)]
    return TensorMirrorSpec.cat(expanded, name=group_name)


class Symmetry:
    """Symmetry method and mirror-loss helper for PPO."""

    def __init__(
        self,
        env: VecEnv,
        method: str | None = None,
        use_mirror_loss: bool = False,
        log_mirror_loss: bool = False,
        mirror_loss_log_interval: int = 100,
        mirror_loss_coeff: float = 0.0,
    ) -> None:
        """Resolve and store symmetry configuration."""
        if method not in (None, "symmetry_augmentation", "weight_projection"):
            raise ValueError(f"Unknown symmetry method: {method!r}.")
        if method == "weight_projection" and use_mirror_loss:
            raise ValueError("Weight projection and mirror loss cannot be enabled together.")
        if log_mirror_loss and mirror_loss_log_interval < 1:
            raise ValueError("mirror_loss_log_interval must be positive.")
        self.env = env
        self.method = method
        self.use_mirror_loss = use_mirror_loss
        self.log_mirror_loss = log_mirror_loss
        self.mirror_loss_log_interval = mirror_loss_log_interval
        self.mirror_loss_coeff = mirror_loss_coeff
        self.specs = env.compile_symmetry()
        if method == "weight_projection" and self.specs is None:
            raise ValueError("Weight projection requires compile_symmetry() to return observation and action specs.")

    def augment_batch(self, batch: RolloutStorage.Batch, original_batch_size: int) -> None:
        """Append mirrored samples to a rollout mini-batch without expanding its storage."""
        batch.observations, batch.actions = self.env.augment_symmetry(
            obs=batch.observations,
            actions=batch.actions,
        )
        augmentation_count = int(batch.observations.batch_size[0] / original_batch_size)
        # Mirrored samples share scalar rollout targets with their original samples.
        batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(augmentation_count, 1)
        batch.values = batch.values.repeat(augmentation_count, 1)
        batch.advantages = batch.advantages.repeat(augmentation_count, 1)
        batch.returns = batch.returns.repeat(augmentation_count, 1)

    def compute_loss(self, actor: MLPModel, batch: RolloutStorage.Batch, original_batch_size: int) -> torch.Tensor:
        """Compute the differentiable mirror loss used for optimization."""
        return self._compute_mirror_loss(actor, batch, original_batch_size)

    @torch.no_grad()
    def compute_metric(self, actor: MLPModel, batch: RolloutStorage.Batch, original_batch_size: int) -> torch.Tensor:
        """Compute a detached mirror metric for logging."""
        return self._compute_mirror_loss(actor, batch, original_batch_size)

    def _compute_mirror_loss(
        self, actor: MLPModel, batch: RolloutStorage.Batch, original_batch_size: int
    ) -> torch.Tensor:
        """Compute mirror consistency for one augmented mini-batch."""
        observations = batch.observations
        if self.method != "symmetry_augmentation":
            observations, _ = self.env.augment_symmetry(obs=observations, actions=None)

        policy_mean = actor(observations)
        _, transformed_mean = self.env.augment_symmetry(obs=None, actions=policy_mean[:original_batch_size])

        prediction = policy_mean[original_batch_size:]
        # The mirrored original-policy output is a fixed target; gradients update only the mirrored-state prediction.
        target = transformed_mean[original_batch_size:].detach()
        return nn.functional.mse_loss(prediction, target)


class SymmetryProjection:
    """Project a Gaussian actor and scalar critic onto their mirror constraints in place."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        obs_specs: Mapping[str, TensorMirrorSpec],
        action_spec: TensorMirrorSpec,
        target: TensorMirrorSpec | None = None,
    ) -> None:
        """Compile parameter permutations once, outside the PPO update graph."""
        if actor.is_recurrent or critic.is_recurrent:
            raise ValueError("Weight projection requires feedforward models.")
        if type(actor.distribution) is not GaussianDistribution or critic.distribution is not None:
            raise ValueError("Weight projection requires a GaussianDistribution actor and a scalar critic.")

        self._params: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._norms: list[tuple[EmpiricalNormalization, TensorMirrorSpec]] = []
        for model, output in ((actor, action_spec), (critic, TensorMirrorSpec([0]))):
            src = self._latent(model.latent_adapter, obs_specs, target if model is actor else None)
            self._mlp(model.head, src, output)

        dist = actor.distribution
        std = dist.std_param if dist.std_type == "scalar" else dist.log_std_param
        self._params.append((std, action_spec.index, torch.ones_like(action_spec.sign)))

    def _normalizer(self, norm: nn.Module, spec: TensorMirrorSpec) -> None:
        if isinstance(norm, nn.Identity):
            return
        if not isinstance(norm, EmpiricalNormalization) or norm.stats_shape != norm.input_shape:
            raise ValueError("Weight projection requires per-feature normalization statistics.")
        self._norms.append((norm, spec.to(norm._mean.device)))

    def _latent(
        self, adapter: nn.Module, obs_specs: Mapping[str, TensorMirrorSpec], target: TensorMirrorSpec | None
    ) -> TensorMirrorSpec:
        if isinstance(adapter, ObsLatentAdapter) and isinstance(adapter.encoder, nn.Identity) and target is None:
            src = TensorMirrorSpec.cat([obs_specs[group] for group in adapter.obs_groups])
            self._normalizer(adapter.obs_normalizer, src)
            return src
        if isinstance(adapter, GroupObsLatentAdapter):
            groups, frame = self.group_specs(adapter, obs_specs, target)
            parts = list(groups.values())
            if frame is not None:
                parts.append(frame)
            return TensorMirrorSpec.cat(parts)
        if hasattr(adapter, "mirror_spec"):
            return adapter.mirror_spec(self, obs_specs, target)
        raise ValueError(f"Unsupported latent adapter for weight projection: {type(adapter).__name__}.")

    def group_specs(
        self, adapter: GroupObsLatentAdapter, obs_specs: Mapping[str, TensorMirrorSpec], target: TensorMirrorSpec | None
    ) -> tuple[dict[str, TensorMirrorSpec], TensorMirrorSpec | None]:
        """Project each encoder and expose its output reflection for custom latent layouts."""
        groups = {}
        for group in adapter.obs_groups:
            src = obs_specs[group]
            self._normalizer(adapter.obs_normalizers[group], src)
            span = adapter.group_latent_slices[group]
            width = span.stop - span.start
            if target is not None:
                if len(target) > width:
                    raise ValueError("Estimation targets must fit in the first encoder output.")
                dst = TensorMirrorSpec.cat([target, self._hidden(width - len(target))])
                target = None
            else:
                dst = self._hidden(width)
            self._mlp(adapter.encoders[group], src, dst)
            groups[group] = dst
        frame = None
        if adapter.append_obs is not None:
            frame = obs_specs[adapter.append_obs_group].select(adapter.append_obs)
        return groups, frame

    @staticmethod
    def _hidden(width: int) -> TensorMirrorSpec:
        # Positive permutations commute with pointwise hidden activations.
        return TensorMirrorSpec(torch.arange(width).flip(0))

    def _mlp(self, module: nn.Module, src: TensorMirrorSpec, output: TensorMirrorSpec) -> None:
        if not isinstance(module, (MLP, nn.Linear)):
            raise ValueError(f"Unsupported module for weight projection: {type(module).__name__}.")
        layers = [module] if isinstance(module, nn.Linear) else module
        last = next(layer for layer in reversed(layers) if isinstance(layer, nn.Linear))
        device = layers[0].weight.device
        src = src.to(device)
        for layer in layers:
            if isinstance(layer, nn.LayerNorm):
                self._params.extend((p, src.index, src.sign) for p in layer.parameters())
            elif isinstance(layer, nn.Linear):
                dst = (output if layer is last else self._hidden(layer.out_features)).to(device)
                if layer.in_features != len(src) or layer.out_features != len(dst):
                    raise ValueError("Mirror specs do not match the MLP input or output dimensions.")
                # Flatten M_out W M_in^T to one signed gather. Keep the original storage for CUDA graphs.
                index = (dst.index[:, None] * len(src) + src.index).flatten()
                sign = (dst.sign[:, None] * src.sign).flatten()
                self._params.append((layer.weight.detach().view(-1), index, sign))
                if layer.bias is not None:
                    self._params.append((layer.bias, dst.index, dst.sign))
                src = dst

    @torch.no_grad()
    def project_parameters_(self) -> None:
        """Average each parameter with its reflection after every optimizer step."""
        for param, index, sign in self._params:
            param.add_(param.index_select(0, index).mul_(sign)).mul_(0.5)

    @torch.no_grad()
    def project_normalizers_(self) -> None:
        """Pool original and reflected moments without duplicating rollout observations."""
        for norm, spec in self._norms:
            mean, var = norm._mean, norm._var
            mirrored_mean = spec(mean)
            # Pooling variances also requires the squared offset of each mean from the pooled mean.
            var.copy_(0.5 * (var + var.index_select(-1, spec.index)) + 0.25 * (mean - mirrored_mean).square())
            mean.copy_(0.5 * (mean + mirrored_mean))
            norm._std.copy_(var.sqrt())


def resolve_symmetry_config(alg_cfg: dict, env: VecEnv) -> dict:
    """Bind the environment only when PPO symmetry is configured."""
    if (symmetry_cfg := alg_cfg.get("symmetry_cfg")) is not None:
        symmetry_cfg["env"] = env
    return alg_cfg
