# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Literal

from isaaclab.utils import configclass


@configclass
class ZRlSymmetryCfg:
    """PPO symmetry settings. Set the entire symmetry_cfg to None to disable symmetry."""

    method: Literal["symmetry_augmentation", "weight_projection"] | None = None
    """Append mirrored minibatch samples or project both MLPs after each optimizer step.

    Leave unset for mirror loss or diagnostics alone. Weight projection requires a Gaussian
    actor and a scalar critic with signed permutation specs supplied by the environment.
    """

    use_mirror_loss: bool = False
    """Optimize the actor mirror loss. Incompatible with weight projection."""

    log_mirror_loss: bool = False
    """Whether to compute a detached mirror-loss diagnostic when mirror loss is disabled. Defaults to False."""

    mirror_loss_log_interval: int = 100
    """PPO update interval for the detached mirror-loss diagnostic. Defaults to 100.

    The metric is computed on only the first mini-batch of a selected update.
    """

    mirror_loss_coeff: float = 0.0
    """The weight for the symmetry-mirror loss. Defaults to 0.0."""
