# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for encoding repeated observations in a rollout."""

import torch
from torch import nn

import pytest

from z_rl.modules.sequence import compact_sequence, encode_sequence


def test_compact_sequence() -> None:
    """Keep each environment's first frame and each change, including a return to a previous frame."""
    images = torch.tensor([[1, 1], [1, 2], [3, 2], [1, 2]]).view(4, 2, 1, 1, 1)
    batches, inverse = compact_sequence(images)
    assert batches.shape == (3, 2, 1, 1, 1)  # Five runs padded to three full batches.
    assert inverse.unique().numel() == 5
    torch.testing.assert_close(encode_sequence(nn.Identity(), batches, inverse), images)


@pytest.mark.parametrize("period", [1, 3, 8])
def test_sequence_gradients(period: int) -> None:
    """Rebuild features after each step and sum gradients from every use of each frame."""
    frames = torch.randn(8, 3, 2, 4, 5).repeat_interleave(period, dim=0)[:8]
    batches, inverse = compact_sequence(frames)
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(40, 8), nn.LayerNorm(8))
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        expected = torch.stack([encoder(frame) for frame in frames])
        actual = encode_sequence(encoder, batches, inverse)
        torch.testing.assert_close(actual, expected)
        weights = torch.randn_like(expected)
        reference = torch.autograd.grad((expected * weights).mean(), encoder.parameters())
        (actual * weights).mean().backward()
        for param, grad in zip(encoder.parameters(), reference, strict=True):
            torch.testing.assert_close(param.grad, grad)
        optimizer.step()
