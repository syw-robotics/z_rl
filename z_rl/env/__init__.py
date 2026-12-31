# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment interfaces for RL and model-based training."""

from .differentiable_env import DifferentiableEnv, Trajectory
from .vec_env import VecEnv

__all__ = ["DifferentiableEnv", "Trajectory", "VecEnv"]
