# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .mlp import MLP
from .projection import build_projection


class RSSMTransition(nn.Module):
    """Deterministic transition for RSSM variants."""

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        deter_dim: int,
        stoch_dim: int,
        *,
        input_projection_cfg: dict[str, Any] | None = None,
        transition_kernal: nn.Module | None = None,
    ) -> None:
        """Project the previous latent and action, then update the state with a GRU."""
        super().__init__()
        if min(embed_dim, deter_dim, stoch_dim) <= 0 or action_dim < 0:
            raise ValueError("RSSM state and embedding widths must be positive. action_dim may be zero.")

        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim

        # input projection for deterministic transition
        self.input_projection = build_projection(stoch_dim + action_dim, input_projection_cfg)

        # if trainsition kernal is not specified, use a default GRUCell
        if transition_kernal is None:
            if input_projection_cfg is None:
                self.transition = nn.GRUCell(stoch_dim + action_dim, deter_dim)
            else:
                self.transition = nn.GRUCell(input_projection_cfg["output_dim"], deter_dim)
        else: 
            self.transition = transition_kernal

    def advance(self, deter: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Advance the deterministic state for one step.

        Args: 
            deter: The deterministic state.
            inputs: The stochastic and action.

        Returns:
            The next deterministic state.
        """
        return self.transition(self.input_projection(inputs), deter)

