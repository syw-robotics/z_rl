# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .mlp import MLP
from z_rl.utils import resolve_nn_activation


def build_projection(input_dim: int, cfg: dict[str, Any] | None) -> nn.Module:
    """Build a configured projection, or an identity module when cfg is None."""
    if cfg is None:
        return nn.Identity()
    hidden_dims = cfg.get("hidden_dims")
    output_dim = cfg.get("output_dim")
    activation = cfg.get("activation")
    last_activation = cfg.get("last_activation")
    if not hidden_dims:
        if output_dim is None:
            raise ValueError("output_dim must be specified when hidden_dims is empty")
        if activation is None:
            return nn.Linear(input_dim, output_dim)
        return nn.Sequential(nn.Linear(input_dim, output_dim), resolve_nn_activation(activation))
    if output_dim is None or activation is None:
        raise ValueError("output_dim and activation must be specified")
    return MLP(input_dim, output_dim, hidden_dims, activation, last_activation)
