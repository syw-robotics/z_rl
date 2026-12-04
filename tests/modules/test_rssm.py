# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSSM sequence, reset and gradient contracts."""

import torch

import pytest

from z_rl.modules import RSSM, RSSMMemory


def make_rssm(action_dim: int = 2) -> RSSM:
    """Build a small model for sequence tests."""
    return RSSM(embed_dim=5, action_dim=action_dim, deter_dim=7, stoch_dim=3, hidden_dim=11)


@pytest.mark.parametrize("action_dim", [0, 2])
def test_observe_matches_steps_without_mutating_inputs(action_dim: int) -> None:
    """Sequence and online inference must use the same action and reset alignment."""
    torch.manual_seed(7)
    model = make_rssm(action_dim)
    embed, action = torch.randn(6, 4, 5), torch.randn(6, 4, action_dim)
    first = torch.zeros(6, 4, dtype=torch.bool)
    first[0, 1] = True
    first[3, 2] = True
    initial = model.initial(4)
    initial["deter"].normal_()
    initial["stoch"].normal_()
    original = {key: value.clone() for key, value in initial.items()}
    original_action = action.clone()
    post, prior = model.observe(embed, action, state=initial, is_first=first, sample=False)
    state = initial
    for t in range(6):
        state, step_prior = model.obs_step(state, embed[t], prev_action=action[t], is_first=first[t], sample=False)
        for key in state:
            torch.testing.assert_close(post[key][t], state[key])
            torch.testing.assert_close(prior[key][t], step_prior[key])
    for key in initial:
        torch.testing.assert_close(initial[key], original[key])
    torch.testing.assert_close(action, original_action)


def test_reset_removes_history_and_incoming_action() -> None:
    """A reset frame must behave like a fresh episode, independently per environment."""
    model = make_rssm()
    embed, action = torch.randn(5, 3, 5), torch.randn(5, 3, 2)
    first = torch.zeros(5, 3, dtype=torch.bool)
    first[2, 0] = True
    post, _ = model.observe(embed, action, is_first=first, sample=False)
    fresh, _ = model.observe(embed[2:, :1], torch.cat((torch.zeros(1, 1, 2), action[3:, :1])), sample=False)
    for key in post:
        torch.testing.assert_close(post[key][2:, :1], fresh[key])
    changed_embed, changed_action = embed.clone(), action.clone()
    changed_embed[:2] += 100
    changed_action[:3] += 100
    changed, _ = model.observe(changed_embed, changed_action, is_first=first, sample=False)
    torch.testing.assert_close(changed["stoch"][2:, 0], post["stoch"][2:, 0])
    assert not torch.allclose(changed["stoch"][2, 1], post["stoch"][2, 1])


def test_current_observation_changes_posterior_not_prior() -> None:
    """Memory and prior precede current-observation fusion; stoch follows it."""
    model = make_rssm()
    state, action = model.initial(4), torch.randn(4, 2)
    first, prior = model.obs_step(state, torch.zeros(4, 5), prev_action=action, sample=False)
    second, other_prior = model.obs_step(state, torch.ones(4, 5), prev_action=action, sample=False)
    imagined = model.img_step(state, action, sample=False)
    torch.testing.assert_close(first["deter"], second["deter"])
    for key in prior:
        torch.testing.assert_close(prior[key], other_prior[key])
        torch.testing.assert_close(prior[key], imagined[key])
    assert not torch.allclose(first["stoch"], second["stoch"])


@pytest.mark.parametrize("sample", [False, True])
def test_prediction_reaches_encoder_and_past_observations(sample: bool) -> None:
    """Supervision through z must train the encoder and memory, including earlier frames."""
    torch.manual_seed(13)
    encoder = torch.nn.Linear(4, 5)
    model = make_rssm()
    obs = torch.randn(4, 2, 4, requires_grad=True)
    post, _ = model.observe(encoder(obs), torch.randn(4, 2, 2), sample=sample)
    model.get_feat(post)[-1].square().mean().backward()
    assert obs.grad[0].abs().sum() > 0
    assert encoder.weight.grad.abs().sum() > 0
    assert model.transition.weight_hh.grad.abs().sum() > 0
    assert model.posterior_net[-1].weight.grad.abs().sum() > 0
    assert model.prior_net[-1].weight.grad is None
    if not sample:
        torch.testing.assert_close(post["stoch"], post["mean"])


@pytest.mark.parametrize("term", ["dyn", "rep"])
def test_kl_stop_gradient_and_unreduced_shape(term: str) -> None:
    """Balanced KL must stop gradients on the intended distribution only."""
    model = make_rssm()
    post_mean = torch.full((3, 2, 3), 0.5, requires_grad=True)
    prior_mean = torch.zeros(3, 2, 3, requires_grad=True)
    post = {"mean": post_mean, "std": torch.ones_like(post_mean)}
    prior = {"mean": prior_mean, "std": torch.ones_like(prior_mean)}
    losses = model.kl_loss(post, prior, free=0)
    assert all(value.shape == (3, 2) for value in losses.values())
    losses[term].mean().backward()
    active, stopped = (prior_mean, post_mean) if term == "dyn" else (post_mean, prior_mean)
    assert active.grad.abs().sum() > 0
    assert stopped.grad is None
    torch.testing.assert_close(losses["kl"], torch.full((3, 2), 0.375))
    torch.testing.assert_close(losses["loss"], 0.5 * losses["dyn"] + 0.1 * losses["rep"])


def test_free_bits_disable_small_kl_gradients() -> None:
    """The free-bits floor must not force matching below its threshold."""
    model = make_rssm()
    mean = torch.full((2, 3), 0.1, requires_grad=True)
    losses = model.kl_loss(
        {"mean": mean, "std": torch.ones_like(mean)},
        {"mean": torch.zeros_like(mean), "std": torch.ones_like(mean)},
        free=1,
    )
    losses["loss"].mean().backward()
    torch.testing.assert_close(mean.grad, torch.zeros_like(mean))


def test_initial_follows_dtype_and_sampling_is_explicit() -> None:
    """Initial distributions stay valid, and eval() does not silently disable sampling."""
    model = make_rssm().double().eval()
    state = model.initial(2)
    assert all(value.dtype == torch.float64 for value in state.values())
    assert torch.isfinite(model.get_dist(state).log_prob(state["stoch"])).all()
    embed, action = torch.zeros(2, 5, dtype=torch.float64), torch.zeros(2, 2, dtype=torch.float64)
    post, _ = model.obs_step(state, embed, prev_action=action, sample=True)
    assert not torch.equal(post["stoch"], post["mean"])


def test_reset_blocks_temporal_gradients() -> None:
    """A new episode must not backpropagate into the preceding episode."""
    model = make_rssm()
    embed = torch.randn(5, 2, 5, requires_grad=True)
    first = torch.zeros(5, 2, dtype=torch.bool)
    first[2, 0] = True
    post, _ = model.observe(embed, torch.randn(5, 2, 2), is_first=first, sample=False)
    model.get_feat(post)[-1].square().mean().backward()
    torch.testing.assert_close(embed.grad[:2, 0], torch.zeros_like(embed.grad[:2, 0]))
    assert embed.grad[:2, 1].abs().sum() > 0


def test_prediction_and_kl_learn_a_delayed_signal() -> None:
    """A minimal supervised world model must learn memory and update the prior head."""
    torch.manual_seed(23)
    model = RSSM(embed_dim=1, deter_dim=12, stoch_dim=4, hidden_dim=16)
    decoder = torch.nn.Linear(16, 1)
    optimizer = torch.optim.Adam([*model.parameters(), *decoder.parameters()], lr=0.01)
    target = torch.tensor([-1.0, 1.0]).repeat(16).reshape(32, 1)
    embed = torch.cat((target.unsqueeze(0), torch.zeros(4, 32, 1)))
    actions = torch.empty(5, 32, 0)
    prior_before = model.prior_net[-1].weight.detach().clone()
    for _ in range(80):
        post, prior = model.observe(embed, actions, sample=False)
        prediction = decoder(model.get_feat(post)[-1])
        loss = (prediction - target).square().mean() + 0.01 * model.kl_loss(post, prior, free=0)["loss"].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        post, _ = model.observe(embed, actions, sample=False)
        remembered_error = (decoder(model.get_feat(post)[-1]) - target).square().mean()
        erased, _ = model.observe(torch.zeros_like(embed), actions, sample=False)
        erased_error = (decoder(model.get_feat(erased)[-1]) - target).square().mean()
    assert remembered_error < 0.1
    assert erased_error > remembered_error + 0.5
    assert not torch.equal(prior_before, model.prior_net[-1].weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_autocast_prediction_and_kl_backward() -> None:
    """GPU world-model training must retain finite KL and gradients under autocast."""
    model = make_rssm().cuda()
    embed = torch.randn(5, 4, 5, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        post, prior = model.observe(embed, torch.randn(5, 4, 2, device="cuda"), sample=True)
        loss = model.get_feat(post).square().mean() + model.kl_loss(post, prior, free=0)["loss"].mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(embed.grad).all()
    assert torch.isfinite(model.transition.weight_hh.grad).all()


def test_custom_memory_transition_and_posterior_mean() -> None:
    """An identity input lets the cell consume the previous stochastic state directly."""
    cell = torch.nn.Bilinear(3, 7, 7)
    head = torch.nn.Linear(12, 3)
    memory = RSSMMemory(5, 7, 3, transition_input=torch.nn.Identity(), transition=cell, posterior_mean=head)
    deter, stoch = torch.randn(2, 7), torch.randn(2, 3)
    memory.reset(hidden_state=(deter.unsqueeze(0), stoch.unsqueeze(0)))
    embed = torch.randn(2, 5)
    expected_deter = cell(stoch, deter)
    expected_stoch = head(torch.cat((expected_deter, embed), dim=-1))
    torch.testing.assert_close(memory(embed)[0], torch.cat((expected_deter, expected_stoch), dim=-1))


def test_memory_reset_and_restore() -> None:
    """Reset only completed environments and allow the original snapshot to be restored."""
    memory = RSSMMemory(5, deter_dim=7, stoch_dim=3, hidden_dim=11)
    embed = torch.randn(2, 5)
    memory(embed)
    snapshot = memory.hidden_state
    expected = memory(embed)
    memory.reset(hidden_state=snapshot)
    memory.reset(torch.tensor([True, False]))
    actual = memory(embed)
    memory.reset()
    fresh = memory(embed)
    torch.testing.assert_close(actual[:, 0], fresh[:, 0])
    torch.testing.assert_close(actual[:, 1], expected[:, 1])
    memory.reset(hidden_state=snapshot)
    torch.testing.assert_close(memory(embed), expected)


def test_memory_detach_truncates_gradients() -> None:
    """Detach one environment while preserving temporal gradients in the other."""
    memory = RSSMMemory(5, deter_dim=7, stoch_dim=3, hidden_dim=11)
    first = torch.randn(2, 5, requires_grad=True)
    memory(first)
    memory.detach_hidden_state(torch.tensor([True, False]))
    memory(torch.randn_like(first)).sum().backward()
    assert first.grad[0].abs().sum() == 0
    assert first.grad[1].abs().sum() > 0
    memory.detach_hidden_state()
    assert all(value.grad_fn is None for value in memory.hidden_state)


def test_action_free_custom_networks_support_observation_and_imagination() -> None:
    """Custom Gaussian heads and transitions support an omitted action in every entry point."""
    prior = torch.nn.Linear(7, 6)
    posterior = torch.nn.Linear(12, 6)
    cell = torch.nn.Bilinear(3, 7, 7)
    model = RSSM(
        5,
        deter_dim=7,
        stoch_dim=3,
        transition_input=torch.nn.Identity(),
        transition=cell,
        prior_net=prior,
        posterior_net=posterior,
    ).double()
    embeds = torch.randn(4, 2, 5, dtype=torch.float64)
    posts, priors = model.observe(embeds, sample=False)
    state = model.initial(2)
    for t, embed in enumerate(embeds):
        imagined = model.img_step(state, sample=False)
        state, _ = model.obs_step(state, embed, sample=False)
        for key in state:
            torch.testing.assert_close(posts[key][t], state[key])
            torch.testing.assert_close(priors[key][t], imagined[key])
    model.kl_loss(posts, priors, free=0)["loss"].mean().backward()
    for net in (cell, prior, posterior):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_action_conditioned_model_requires_aligned_actions() -> None:
    """A configured action must be provided with the right time and environment dimensions."""
    model = make_rssm()
    with pytest.raises(ValueError, match="prev_action"):
        model.img_step(model.initial(2), sample=False)
    with pytest.raises(ValueError, match="prev_action"):
        model.observe(torch.zeros(3, 2, 5), torch.zeros(2, 3, 2), sample=False)
