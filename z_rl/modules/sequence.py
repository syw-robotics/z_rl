# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Encode consecutive repeated observations once per optimizer step."""

import torch
from torch import nn
from torch.nn import functional as F

# Example:
# A vision student may read the same depth image for several control steps. The same
# applies to a policy that holds a LiDAR scan until the sensor publishes a new one.
# Pack only the sensor input. Restore per-step features before combining them with
# proprioception or updating recurrent state, since both can change on every step.
def compact_sequence(observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a [time, batch, ...] rollout and return the [time, batch] indices that restore it.

    Compare complete observations within each environment. Pad the last batch so the encoder
    always sees its usual batch size. The indices never reference padding.
    """
    time, batch = observations.shape[:2]
    # For one environment, [A, A, B, B, A] keeps [A, B, A] with inverse indices [0, 0, 1, 1, 2].
    starts = observations.new_ones((batch, time), dtype=torch.bool)
    starts[:, 1:] = (observations[1:] != observations[:-1]).flatten(2).any(-1).T
    env, step = starts.nonzero(as_tuple=True)
    inverse = starts.flatten().cumsum(0).sub_(1).view_as(starts).T.contiguous()

    indices = F.pad(step * batch + env, (0, -env.numel() % batch))
    packed = observations.flatten(0, 1).index_select(0, indices)
    return packed.unflatten(0, (-1, batch)), inverse


def encode_sequence(encoder: nn.Module, packed: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
    """Encode packed observations and restore per-step features, summing repeated uses in backward.

    Use a deterministic, sample-independent encoder and observations that do not require gradients.
    Reuse the packed inputs across epochs, but re-encode after each optimizer step.
    """
    features = torch.cat([encoder(batch) for batch in packed])
    return features.index_select(0, inverse.flatten()).unflatten(0, inverse.shape)
