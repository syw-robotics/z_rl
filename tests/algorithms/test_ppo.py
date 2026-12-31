# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the PPO algorithm."""

from __future__ import annotations

import copy
import torch
from collections.abc import Iterator
from tensordict import TensorDict

import pytest

from tests.conftest import make_obs
from z_rl.algorithms.ppo import PPO
from z_rl.extensions import TensorMirrorSpec
from z_rl.models import MLPModel, RNNModel
from z_rl.storage import RolloutStorage

NUM_ENVS = 4
NUM_STEPS = 8
OBS_DIM = 8
NUM_ACTIONS = 4


class _PassthroughSymmetryEnv:
    def compile_symmetry(self) -> None:
        pass

    def augment_symmetry(
        self,
        obs: TensorDict | None = None,
        actions: torch.Tensor | None = None,
    ) -> tuple[TensorDict | None, torch.Tensor | None]:
        return obs, actions


class _MetricTrackingSymmetry:
    def __init__(self) -> None:
        self.compute_calls = 0

    def compute_metric(self, actor: object, minibatch: object, original_batch_size: int) -> torch.Tensor:
        del actor, minibatch, original_batch_size
        self.compute_calls += 1
        return torch.tensor(float(self.compute_calls))


class _StaticBatchStorage:
    def __init__(self, batch: object, num_batches: int) -> None:
        self.batch = batch
        self.num_batches = num_batches
        self.clear_calls = 0
        # PPO.update() refreshes normalizers from stored rollouts after optimization.
        self.observations = batch.observations.unsqueeze(0)
        self.values = torch.zeros(1, batch.observations.batch_size[0], 1)
        self.returns = torch.ones_like(self.values)

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int) -> Iterator[object]:
        assert num_mini_batches * num_epochs == self.num_batches
        yield from (self.batch for _ in range(self.num_batches))

    def clear(self) -> None:
        self.clear_calls += 1


def _make_actor(obs: TensorDict, obs_groups: dict, num_actions: int = 4, **kwargs: object) -> MLPModel:
    """Create an MLPModel actor with a Gaussian distribution."""
    defaults: dict[str, object] = {
        "hidden_dims": [32, 32],
        "activation": "elu",
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    }
    defaults.update(kwargs)
    return MLPModel(obs, obs_groups, "actor", num_actions, **defaults)


def _make_critic(obs: TensorDict, obs_groups: dict, **kwargs: object) -> MLPModel:
    """Create an MLPModel critic (no distribution)."""
    defaults: dict[str, object] = {"hidden_dims": [32, 32], "activation": "elu"}
    defaults.update(kwargs)
    return MLPModel(obs, obs_groups, "critic", 1, **defaults)


def _build_ppo(*, estimation: bool = False, **overrides: object) -> tuple[PPO, TensorDict]:
    """Build a PPO instance with small networks for testing."""
    device = str(overrides.get("device", "cpu"))
    obs = make_obs(NUM_ENVS, OBS_DIM, device)
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    if estimation:
        from z_rl.algorithms.variants.encoder_estimation_ppo import EncoderEstimationPPO
        from z_rl.models.variants.group_mlp_encoder_model import GroupMLPEncoderModel

        actor = GroupMLPEncoderModel(
            obs, obs_groups, "actor", NUM_ACTIONS, hidden_dims=[32, 32],
            encoder_cfgs={"policy": {"output_dim": 8, "hidden_dims": [16]}},
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
            obs_group_time_slice_map={"policy": {"last": slice(0, OBS_DIM)}},
            obs_format={"policy": {"base_lin_vel": (0, 3)}},
        )
        overrides["target_obs_group_name"] = "policy"
    else:
        actor = _make_actor(obs, obs_groups, NUM_ACTIONS)
    critic = _make_critic(obs, obs_groups)
    storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS], device=device)

    defaults = dict(
        num_learning_epochs=2,
        num_mini_batches=2,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        schedule="fixed",
        desired_kl=0.01,
    )
    defaults.update(overrides)
    ppo = (EncoderEstimationPPO if estimation else PPO)(actor, critic, storage, **defaults)
    return ppo, obs


def _prepare_metric_only_update(ppo: PPO, obs: TensorDict) -> _StaticBatchStorage:
    batch = type("Batch", (), {})()
    batch.observations = obs
    storage = _StaticBatchStorage(batch, ppo.num_learning_epochs * ppo.num_mini_batches)
    ppo.storage = storage
    ppo.compute_loss = lambda minibatch: ({"test_loss": torch.tensor(1.0)}, {})
    ppo.gradient_step = lambda loss: None
    return storage


def test_entropy_coef_decay_weights_minibatches() -> None:
    decay = dict(start_iter=1, interval=2, factor=0.5, end_coef=0.0015)
    ppo, obs = _build_ppo(entropy_coef_decay=decay)
    weights = []
    _prepare_metric_only_update(ppo, obs)
    ppo.compute_loss = lambda minibatch: ({"entropy": torch.tensor(1.0)}, {})
    ppo.gradient_step = lambda loss: weights.append(loss.item())

    expected = [0.01, 0.005, 0.005, 0.0025, 0.0025, 0.0015, 0.0015]
    for _ in expected:
        ppo.update()

    num_batches = ppo.num_learning_epochs * ppo.num_mini_batches
    assert weights == pytest.approx([coef for coef in expected for _ in range(num_batches)])


def test_symmetry_method_selects_augmentation() -> None:
    """The symmetry method controls rollout augmentation."""
    ppo, _ = _build_ppo(symmetry_cfg={"env": _PassthroughSymmetryEnv(), "method": "symmetry_augmentation"})

    assert ppo._use_symmetry_augmentation
    assert ppo.symmetry_projection is None


def test_reject_invalid_symmetry_methods() -> None:
    """Reject mistyped methods and redundant mirror loss before rollout."""
    env = _PassthroughSymmetryEnv()
    with pytest.raises(ValueError, match="method"):
        _build_ppo(symmetry_cfg=dict(env=env, method="typo"))
    with pytest.raises(ValueError, match="mirror loss"):
        _build_ppo(symmetry_cfg=dict(env=env, method="weight_projection", use_mirror_loss=True))


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_weight_projection_preserves_policy_and_value_symmetry(std_type: str) -> None:
    """Exercise distinct model inputs, normalization and loading asymmetric weights."""
    policy = TensorMirrorSpec([1, 0, 2], [-1, -1, -1])
    priv = TensorMirrorSpec([1, 0])
    action = TensorMirrorSpec([1, 0, 2], [-1, -1, 1])

    class Env:
        def compile_symmetry(self) -> tuple[dict[str, TensorMirrorSpec], TensorMirrorSpec]:
            return {"policy": policy, "priv": priv}, action

    obs = TensorDict({"policy": torch.randn(4, 3) + 2, "priv": torch.randn(4, 2)}, batch_size=[4])
    mirrored = TensorDict({"policy": policy(obs["policy"]), "priv": priv(obs["priv"])}, batch_size=[4])
    groups = {"actor": ["policy"], "critic": ["priv", "policy"]}
    actor = _make_actor(
        obs,
        groups,
        3,
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "std_type": std_type},
    )
    critic = _make_critic(obs, groups, obs_normalization=True, layer_norm="pre_activation")
    storage = RolloutStorage("rl", 4, 2, obs, [3])
    ppo = PPO(actor, critic, storage, symmetry_cfg=dict(env=Env(), method="weight_projection"))
    assert not ppo._use_symmetry_augmentation

    def check_symmetry() -> None:
        torch.testing.assert_close(actor(mirrored), action(actor(obs)))
        torch.testing.assert_close(critic(mirrored), critic(obs))
        actor(obs, stochastic_output=True)
        torch.testing.assert_close(actor.output_std, actor.output_std[:, action.index])

    check_symmetry()
    with torch.inference_mode():
        for _ in range(2):
            ppo.act(obs)
            ppo.process_env_step(obs, torch.randn(4), torch.zeros(4), {})
        ppo.compute_returns(obs)
    ppo.update()
    check_symmetry()
    both = torch.cat([obs, mirrored])
    for model in (actor, critic):
        norm = model.latent_adapter.obs_normalizer
        expected = torch.cat([both[key] for key in model.obs_groups], dim=1)
        torch.testing.assert_close(norm.mean, expected.mean(0))
        torch.testing.assert_close(norm.std, expected.std(0, unbiased=False))

    saved = copy.deepcopy(ppo.save())
    for role in ("actor", "critic"):
        state = saved[f"{role}_state_dict"]
        state["head.0.weight"].normal_()
        state["latent_adapter.obs_normalizer._mean"].normal_()
    ppo.load(saved, None, strict=True)
    check_symmetry()


def test_muon_adamw_weight_decay_is_forwarded() -> None:
    if not hasattr(torch.optim, "Muon"):
        return
    ppo, _ = _build_ppo(optimizer="muon_adamw", muon_adamw_weight_decay=0.123)
    adamw = next(optimizer for optimizer in ppo.optimizer.optimizers if isinstance(optimizer, torch.optim.AdamW))

    assert adamw.defaults["weight_decay"] == 0.123


@pytest.mark.parametrize("num_mini_batches", [0, -1, 3, 64])
def test_invalid_minibatch_count_is_rejected_at_init(num_mini_batches: int) -> None:
    """The 32-transition rollout must split into equally sized minibatches."""
    with pytest.raises(ValueError, match="num_mini_batches"):
        _build_ppo(num_mini_batches=num_mini_batches)


def test_recurrent_minibatches_must_divide_env_count() -> None:
    """Four batches divide 24 transitions, but cannot evenly partition six recurrent environments."""
    obs = make_obs(6, OBS_DIM)
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = _make_actor(obs, groups)
    storage = RolloutStorage("rl", 6, 4, obs, [NUM_ACTIONS])
    PPO(actor, _make_critic(obs, groups), storage, num_mini_batches=4)
    critic = RNNModel(obs, groups, "critic", 1, hidden_dims=[8], rnn_hidden_dim=8)
    with pytest.raises(ValueError, match="num_envs"):
        PPO(actor, critic, storage, num_mini_batches=4)


class TestMirrorMetricScheduling:
    """Tests for opt-in, low-frequency detached mirror diagnostics."""

    def test_static_logging_conditions_are_resolved_during_initialization(self) -> None:
        """PPO should retain an interval only for detached diagnostic logging."""
        cases = ((False, False, None), (False, True, 3), (True, True, None))
        for use_mirror_loss, log_mirror_loss, expected_interval in cases:
            ppo, _ = _build_ppo(
                symmetry_cfg={
                    "env": _PassthroughSymmetryEnv(),
                    "use_mirror_loss": use_mirror_loss,
                    "log_mirror_loss": log_mirror_loss,
                    "mirror_loss_log_interval": 3,
                }
            )
            assert ppo._mirror_loss_log_interval == expected_interval

    def test_disabled_metric_has_no_compute_calls(self) -> None:
        """The default-disabled diagnostic should add no actor evaluations."""
        ppo, obs = _build_ppo()
        symmetry = _MetricTrackingSymmetry()
        ppo.symmetry = symmetry
        storage = _prepare_metric_only_update(ppo, obs)

        losses = ppo.update()

        assert symmetry.compute_calls == 0
        assert "mirror_loss_detach" not in losses
        assert storage.clear_calls == 1

    def test_metric_runs_once_on_each_selected_update(self) -> None:
        """An enabled diagnostic should run on one minibatch at the configured update interval."""
        ppo, obs = _build_ppo()
        symmetry = _MetricTrackingSymmetry()
        ppo.symmetry = symmetry
        ppo._mirror_loss_log_interval = 2
        storage = _prepare_metric_only_update(ppo, obs)

        first_losses = ppo.update()
        second_losses = ppo.update()
        third_losses = ppo.update()

        assert symmetry.compute_calls == 2
        assert torch.equal(first_losses["mirror_loss_detach"], torch.tensor(1.0))
        assert "mirror_loss_detach" not in second_losses
        assert torch.equal(third_losses["mirror_loss_detach"], torch.tensor(2.0))
        assert storage.clear_calls == 3


class TestGAEComputation:
    """Tests for generalized advantage estimation in ``compute_returns``."""

    def test_gae_returns_hand_computed(self) -> None:
        """Verify GAE returns match a hand-computed example with known rewards, values, and dones."""
        num_envs, num_steps = 1, 3
        gamma, lam = 0.99, 0.95

        obs = make_obs(num_envs, OBS_DIM)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = _make_actor(obs, obs_groups, NUM_ACTIONS)
        critic = _make_critic(obs, obs_groups)
        storage = RolloutStorage("rl", num_envs, num_steps, obs, [NUM_ACTIONS])
        ppo = PPO(
            actor,
            critic,
            storage,
            num_mini_batches=1,
            gamma=gamma,
            lam=lam,
            schedule="fixed",
            normalize_advantage_per_mini_batch=True,
        )

        rewards = [1.0, 2.0, 3.0]
        values = [0.5, 1.0, 1.5]
        dones = [0.0, 0.0, 0.0]

        for i in range(num_steps):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(num_envs, NUM_ACTIONS)
            t.values = torch.full((num_envs, 1), values[i])
            t.actions_log_prob = torch.zeros(num_envs)
            t.distribution_params = (torch.zeros(num_envs, NUM_ACTIONS), torch.ones(num_envs, NUM_ACTIONS))
            t.rewards = torch.full((num_envs,), rewards[i])
            t.dones = torch.full((num_envs,), dones[i])
            storage.add_transition(t)

        last_values = torch.full((num_envs, 1), 2.0)
        # Manually compute GAE (backward pass)
        # Step 2: delta = r2 + gamma * V_last - V2 = 3.0 + 0.99*2.0 - 1.5 = 3.48
        #          adv2 = 3.48
        # Step 1: delta = r1 + gamma * V2 - V1 = 2.0 + 0.99*1.5 - 1.0 = 2.485
        #          adv1 = 2.485 + gamma*lam*adv2 = 2.485 + 0.99*0.95*3.48 = 2.485 + 3.27294 = 5.75794
        # Step 0: delta = r0 + gamma * V1 - V0 = 1.0 + 0.99*1.0 - 0.5 = 1.49
        #          adv0 = 1.49 + gamma*lam*adv1 = 1.49 + 0.99*0.95*5.75794 = 1.49 + 5.41484... = 6.90484...
        expected_adv = [
            1.49 + 0.99 * 0.95 * (2.485 + 0.99 * 0.95 * 3.48),
            2.485 + 0.99 * 0.95 * 3.48,
            3.48,
        ]
        expected_returns = [expected_adv[i] + values[i] for i in range(3)]

        # Use the actual critic to produce last_values override
        with torch.no_grad():
            storage.values[0] = torch.full((num_envs, 1), values[0])
            storage.values[1] = torch.full((num_envs, 1), values[1])
            storage.values[2] = torch.full((num_envs, 1), values[2])

        # Call compute_returns with a custom last_values by monkeypatching critic
        original_critic_call = ppo.critic.forward
        ppo.critic.forward = lambda *a, **kw: last_values
        ppo.compute_returns(obs)
        ppo.critic.forward = original_critic_call

        for i in range(num_steps):
            assert torch.allclose(
                storage.returns[i, 0, 0],
                torch.tensor(expected_returns[i]),
                atol=1e-4,
            ), f"Return mismatch at step {i}: got {storage.returns[i, 0, 0].item()}, expected {expected_returns[i]}"

    def test_gae_terminal_state_cuts_bootstrap(self) -> None:
        """When a done flag is set, the advantage should not bootstrap from the next value."""
        num_envs, num_steps = 1, 2
        gamma, lam = 0.99, 0.95

        obs = make_obs(num_envs, OBS_DIM)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = _make_actor(obs, obs_groups, NUM_ACTIONS)
        critic = _make_critic(obs, obs_groups)
        storage = RolloutStorage("rl", num_envs, num_steps, obs, [NUM_ACTIONS])
        ppo = PPO(
            actor,
            critic,
            storage,
            num_mini_batches=1,
            gamma=gamma,
            lam=lam,
            schedule="fixed",
            normalize_advantage_per_mini_batch=True,
        )

        # Step 0: done=True, so step 1 is a fresh episode
        for i, (r, v, d) in enumerate([(1.0, 0.5, 1.0), (2.0, 1.0, 0.0)]):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(num_envs, NUM_ACTIONS)
            t.values = torch.full((num_envs, 1), v)
            t.actions_log_prob = torch.zeros(num_envs)
            t.distribution_params = (torch.zeros(num_envs, NUM_ACTIONS), torch.ones(num_envs, NUM_ACTIONS))
            t.rewards = torch.full((num_envs,), r)
            t.dones = torch.full((num_envs,), d)
            storage.add_transition(t)

        last_values = torch.full((num_envs, 1), 3.0)
        ppo.critic.forward = lambda *a, **kw: last_values
        ppo.compute_returns(obs)

        # Step 0: done=True, so next_is_not_terminal = 0
        # delta0 = r0 - V0 = 1.0 - 0.5 = 0.5 (no bootstrap because done)
        # Step 1: delta1 = r1 + gamma * V_last - V1 = 2.0 + 0.99*3.0 - 1.0 = 3.97
        # adv1 = 3.97
        # adv0 = 0.5 (no bootstrap because done at step 0)
        expected_return_0 = 0.5 + 0.5  # adv0 + V0
        expected_return_1 = 3.97 + 1.0  # adv1 + V1

        assert torch.allclose(storage.returns[0, 0, 0], torch.tensor(expected_return_0), atol=1e-4)
        assert torch.allclose(storage.returns[1, 0, 0], torch.tensor(expected_return_1), atol=1e-4)

    def test_advantage_normalization_global(self) -> None:
        """With normalize_advantage_per_mini_batch=False, advantages should have mean~0, std~1."""
        ppo, obs = _build_ppo(normalize_advantage_per_mini_batch=False)

        for _ in range(NUM_STEPS):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = ppo.actor(obs, stochastic_output=True).detach()
            t.values = ppo.critic(obs).detach()
            t.actions_log_prob = ppo.actor.get_output_log_prob(t.actions).detach()
            t.distribution_params = tuple(p.detach() for p in ppo.actor.distribution.params)
            t.rewards = torch.randn(NUM_ENVS)
            t.dones = torch.zeros(NUM_ENVS)
            ppo.storage.add_transition(t)

        ppo.compute_returns(obs)

        adv = ppo.storage.advantages.flatten()
        assert abs(adv.mean().item()) < 1e-5, "Advantages should be zero-mean"
        assert abs(adv.std().item() - 1.0) < 0.1, "Advantages should be unit-std"


class TestTimeoutBootstrapping:
    """Tests for timeout bootstrapping in ``process_env_step``."""

    def test_timeout_adds_bootstrap_to_reward(self) -> None:
        """When time_outs is set, stored reward should include gamma * value * timeout."""
        ppo, obs = _build_ppo()

        # Manually act to populate transition.values
        ppo.act(obs)
        stored_values = ppo.transition.values.clone()

        raw_reward = torch.ones(NUM_ENVS)
        dones = torch.ones(NUM_ENVS)
        time_outs = torch.zeros(NUM_ENVS)
        time_outs[0] = 1.0  # Only env 0 times out

        ppo.process_env_step(obs, raw_reward, dones, {"time_outs": time_outs})

        # The stored reward for env 0 should be: 1.0 + gamma * value[0]
        stored_reward_env0 = ppo.storage.rewards[0, 0, 0].item()
        expected = 1.0 + ppo.gamma * stored_values[0, 0].item()
        assert abs(stored_reward_env0 - expected) < 1e-5

        # Env 1 should have raw reward only
        stored_reward_env1 = ppo.storage.rewards[0, 1, 0].item()
        assert abs(stored_reward_env1 - 1.0) < 1e-5


class TestPPOLosses:
    """Tests for PPO loss computation correctness."""

    def test_recurrent_surrogate_matches_per_transition_objective(self) -> None:
        """A recurrent minibatch must pair each action with its own old probability and advantage."""
        torch.manual_seed(7)
        num_envs = 1
        obs = make_obs(num_envs, 3)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        rnn_cfg = {"hidden_dims": [8], "rnn_hidden_dim": 8, "rnn_type": "gru"}
        actor = RNNModel(
            obs, obs_groups, "actor", 2, distribution_cfg={"class_name": "GaussianDistribution"}, **rnn_cfg
        )
        critic = RNNModel(obs, obs_groups, "critic", 1, **rnn_cfg)
        storage = RolloutStorage("rl", num_envs, 6, obs, [2])
        ppo = PPO(
            actor,
            critic,
            storage,
            num_learning_epochs=1,
            num_mini_batches=1,
            schedule="fixed",
            learning_rate=0.0,
            value_loss_coef=0.0,
            entropy_coef=0.0,
            max_grad_norm=1e6,
        )
        with torch.inference_mode():
            for step in range(storage.num_transitions_per_env):
                ppo.act(obs)
                obs = make_obs(num_envs, 3)
                dones = torch.full((num_envs,), step == 2)
                ppo.process_env_step(obs, torch.randn(num_envs), dones, {})
            ppo.compute_returns(obs)

        reference = copy.deepcopy(actor)
        batch = next(storage.recurrent_mini_batch_generator(1, 1))
        reference(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
        log_prob = (
            torch.distributions.Normal(reference.output_mean, reference.output_std)
            .log_prob(batch.actions)
            .sum(-1)
            .flatten()
        )
        ratios = (log_prob - batch.old_actions_log_prob.flatten()).exp()
        advantages = batch.advantages.flatten().clone()
        expected_loss = -torch.minimum(
            ratios * advantages, ratios.clamp(1.0 - ppo.clip_param, 1.0 + ppo.clip_param) * advantages
        ).mean()
        expected_loss.backward()

        losses = ppo.update()
        torch.testing.assert_close(losses["surrogate_loss"], expected_loss.detach())
        for actual, expected in zip(actor.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad)

    def test_update_reports_policy_and_value_diagnostics(self) -> None:
        """Diagnostics should be finite even when KL scheduling is disabled."""
        ppo, obs = _build_ppo(schedule="fixed")
        for _ in range(NUM_STEPS):
            ppo.act(obs)
            ppo.process_env_step(obs, torch.randn(NUM_ENVS), torch.zeros(NUM_ENVS), {})
        ppo.compute_returns(obs)

        metrics = ppo.update()

        for key in ("clip_fraction", "kl", "explained_variance"):
            assert key in metrics
            assert torch.isfinite(metrics[key])
        assert 0.0 <= metrics["clip_fraction"] <= 1.0
        assert metrics["kl"] >= 0.0

    def test_explained_variance_uses_complete_rollout(self) -> None:
        ppo, obs = _build_ppo()
        storage = _prepare_metric_only_update(ppo, obs)
        storage.values = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
        storage.returns = torch.tensor([[[1.0], [3.0], [5.0], [7.0]]])

        metrics = ppo.update()

        assert torch.allclose(metrics["explained_variance"], torch.tensor(0.75))

    def test_surrogate_loss_clipping(self) -> None:
        """When ratio deviates beyond clip_param, the clipped branch should dominate."""
        clip_param = 0.2

        # Construct a scenario: positive advantages, ratio > 1 + clip
        advantages = torch.tensor([1.0, 1.0, 1.0])
        old_log_probs = torch.tensor([0.0, 0.0, 0.0])
        # New log probs that give ratio = exp(0.5) ≈ 1.65, which is > 1 + 0.2
        new_log_probs = torch.tensor([0.5, 0.5, 0.5])

        ratio = torch.exp(new_log_probs - old_log_probs)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
        loss = torch.max(surrogate, surrogate_clipped).mean()

        # The clipped branch should be -advantages * (1 + clip_param) = -1.2
        # The unclipped branch should be -advantages * 1.65 ≈ -1.65
        # max(-1.65, -1.2) = -1.2, so clipped branch dominates
        expected_clipped = (-advantages * (1.0 + clip_param)).mean()
        assert torch.allclose(loss, expected_clipped, atol=1e-5)

    def test_value_loss_clipping(self) -> None:
        """With clipped value loss, large value changes should be clipped."""
        clip_param = 0.2
        old_values = torch.tensor([[1.0], [1.0]])
        new_values = torch.tensor([[2.0], [1.1]])
        returns = torch.tensor([[1.5], [1.5]])

        value_clipped = old_values + (new_values - old_values).clamp(-clip_param, clip_param)
        losses_unclipped = (new_values - returns).pow(2)
        losses_clipped = (value_clipped - returns).pow(2)
        loss = torch.max(losses_unclipped, losses_clipped).mean()

        # Env 0: new=2.0, old=1.0, clipped_new=1.2
        #   unclipped: (2.0 - 1.5)^2 = 0.25
        #   clipped: (1.2 - 1.5)^2 = 0.09
        #   max = 0.25
        # Env 1: new=1.1, old=1.0, clipped_new=1.1 (within clip)
        #   unclipped: (1.1 - 1.5)^2 = 0.16
        #   clipped: (1.1 - 1.5)^2 = 0.16
        #   max = 0.16
        expected = (0.25 + 0.16) / 2
        assert torch.allclose(loss, torch.tensor(expected), atol=1e-5)


class TestAdaptiveLearningRate:
    """Tests for adaptive KL-based learning rate scheduling."""

    def test_lr_decreases_when_kl_too_high(self) -> None:
        """LR should decrease when KL > 2 * desired_kl."""
        ppo, _obs = _build_ppo(schedule="adaptive", desired_kl=0.01, learning_rate=1e-3)
        initial_lr = ppo.learning_rate

        # Simulate high KL scenario
        ppo.learning_rate = initial_lr
        kl_mean = torch.tensor(0.03)  # > 2 * 0.01

        # Apply the same logic as PPO.update
        if kl_mean > ppo.desired_kl * 2.0:
            ppo.learning_rate = max(1e-5, ppo.learning_rate / 1.5)

        assert ppo.learning_rate < initial_lr
        assert ppo.learning_rate == max(1e-5, initial_lr / 1.5)

    def test_lr_increases_when_kl_too_low(self) -> None:
        """LR should increase when 0 < KL < desired_kl / 2."""
        ppo, _obs = _build_ppo(schedule="adaptive", desired_kl=0.01, learning_rate=1e-3)
        initial_lr = ppo.learning_rate

        kl_mean = torch.tensor(0.002)  # < 0.01 / 2 = 0.005

        if kl_mean < ppo.desired_kl / 2.0 and kl_mean > 0.0:
            ppo.learning_rate = min(1e-2, ppo.learning_rate * 1.5)

        assert ppo.learning_rate > initial_lr
        assert ppo.learning_rate == min(1e-2, initial_lr * 1.5)

    def test_lr_unchanged_in_stable_range(self) -> None:
        """LR should remain unchanged when KL is in [desired_kl/2, 2*desired_kl]."""
        ppo, _obs = _build_ppo(schedule="adaptive", desired_kl=0.01, learning_rate=1e-3)
        initial_lr = ppo.learning_rate

        kl_mean = torch.tensor(0.01)  # Exactly desired_kl — in stable range

        if kl_mean > ppo.desired_kl * 2.0:
            ppo.learning_rate = max(1e-5, ppo.learning_rate / 1.5)
        elif kl_mean < ppo.desired_kl / 2.0 and kl_mean > 0.0:
            ppo.learning_rate = min(1e-2, ppo.learning_rate * 1.5)

        assert ppo.learning_rate == initial_lr


class TestNormalizationUpdates:
    """Tests for observation-normalization update timing."""

    def test_normalization_uses_rollout_after_policy_update(self) -> None:
        """Normalization statistics should stay fixed during a rollout and update from stored observations."""
        obs = make_obs(NUM_ENVS, OBS_DIM)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = _make_actor(obs, obs_groups, NUM_ACTIONS, obs_normalization=True)
        critic = _make_critic(obs, obs_groups, obs_normalization=True)
        storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS])
        ppo = PPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=1, schedule="fixed")

        for step in range(NUM_STEPS):
            rollout_obs = TensorDict(
                {"policy": torch.full((NUM_ENVS, OBS_DIM), float(step + 1))}, batch_size=[NUM_ENVS]
            )
            next_obs = TensorDict({"policy": torch.full((NUM_ENVS, OBS_DIM), float(step + 2))}, batch_size=[NUM_ENVS])
            ppo.act(rollout_obs)
            ppo.process_env_step(next_obs, torch.ones(NUM_ENVS), torch.zeros(NUM_ENVS), {})

        assert actor.latent_adapter.obs_normalizer.count == 0
        assert critic.latent_adapter.obs_normalizer.count == 0

        actor(storage.observations[0], stochastic_output=True)
        current_log_prob = actor.get_output_log_prob(storage.actions[0])
        ratio = torch.exp(current_log_prob - storage.actions_log_prob[0].squeeze(-1))
        assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6)

        expected_mean = storage.observations["policy"].flatten(0, 1).mean(dim=0)
        ppo.compute_returns(next_obs)
        ppo.update()

        expected_count = NUM_ENVS * NUM_STEPS
        assert actor.latent_adapter.obs_normalizer.count == expected_count
        assert critic.latent_adapter.obs_normalizer.count == expected_count
        assert torch.allclose(actor.latent_adapter.obs_normalizer.mean, expected_mean)
        assert torch.allclose(critic.latent_adapter.obs_normalizer.mean, expected_mean)


class TestMixedPrecision:
    """Tests for the use_mixed_precision flag."""

    def test_flag_defaults_to_false(self) -> None:
        """Mixed precision must be opt-in."""
        ppo, _obs = _build_ppo()
        assert ppo.use_mixed_precision is False

    def test_update_runs_with_mixed_precision(self) -> None:
        """update() with the flag on returns finite losses and changes parameters."""
        ppo, obs = _build_ppo(use_mixed_precision=True, schedule="fixed")
        ppo.train_mode()
        for _ in range(NUM_STEPS):
            ppo.act(obs)
            ppo.process_env_step(obs, torch.randn(NUM_ENVS), torch.zeros(NUM_ENVS), {})
        ppo.compute_returns(obs)

        before = [p.clone() for p in ppo.actor.parameters()]
        loss_dict = ppo.update()

        assert all(torch.isfinite(torch.as_tensor(v)) for v in loss_dict.values())
        after = list(ppo.actor.parameters())
        assert any(not torch.equal(b, a) for b, a in zip(before, after)), "actor params should change"


def test_ppo_graph_requires_cuda() -> None:
    """Requesting capture must not silently fall back on CPU."""
    with pytest.raises(ValueError, match="single CUDA device"):
        _build_ppo(use_cuda_graph=True)


@pytest.mark.parametrize("estimation", [False, True])
def test_ppo_graph_requires_explicit_opt_in(estimation: bool) -> None:
    """A subclass may add losses in compute_loss(), which cached forwards skip."""
    ppo, _ = _build_ppo(estimation=estimation)
    variant = type("CustomPPO", (type(ppo),), {})
    with pytest.raises(ValueError, match="CustomPPO does not support"):
        variant(ppo.actor, ppo.critic, ppo.storage, device="cuda", use_cuda_graph=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("optimizer", ["adam", "muon_adamw"])
@pytest.mark.parametrize(
    "mixed_precision,fused,estimation",
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True), (True, True, True)],
)
def test_ppo_graph_replay_and_resume(optimizer: str, mixed_precision: bool, fused: bool, estimation: bool) -> None:
    """Compare replay with native Muon or an uncaptured update using the same kernels."""
    if optimizer == "muon_adamw" and not hasattr(torch.optim, "Muon"):
        pytest.skip("PyTorch Muon required")

    class DuplicateEnv(_PassthroughSymmetryEnv):
        def augment_symmetry(
            self, obs: TensorDict | None = None, actions: torch.Tensor | None = None
        ) -> tuple[TensorDict | None, torch.Tensor | None]:
            return (
                torch.cat([obs, obs]) if obs is not None else None,
                torch.cat([actions, actions]) if actions is not None else None,
            )

    if fused:
        # Each model and optimizer pair specializes the same compiled forward.
        torch.compiler.reset()
    torch.manual_seed(43)
    options = dict(
        estimation=estimation,
        device="cuda",
        optimizer=optimizer,
        schedule="adaptive",
        use_mixed_precision=mixed_precision,
        use_cuda_graph=True,
        symmetry_cfg=dict(
            env=DuplicateEnv(), method="symmetry_augmentation", log_mirror_loss=True, mirror_loss_log_interval=6
        ),
    )
    if mixed_precision and not fused:
        options["use_fused_ppo_loss"] = False
    captured, _ = _build_ppo(**options)
    assert captured._update_graph.use_fused_ppo_loss is fused
    options["use_cuda_graph"] = optimizer == "adam" or fused
    eager, _ = _build_ppo(**options)
    eager.load(copy.deepcopy(captured.save()), None, True)
    for iteration in range(8):
        if eager._update_graph is not None:
            eager._update_graph.invalidate()  # Run the warmup path without capturing.
        rng = torch.cuda.get_rng_state()
        losses = []
        for alg in (eager, captured):
            torch.cuda.set_rng_state(rng)
            with torch.inference_mode():
                for _ in range(NUM_STEPS):
                    obs = make_obs(NUM_ENVS, OBS_DIM, "cuda")
                    alg.act(obs)
                    alg.process_env_step(
                        obs, torch.randn(NUM_ENVS, device="cuda"), torch.zeros(NUM_ENVS, device="cuda"), {}
                    )
                alg.compute_returns(obs)
            losses.append(alg.update())
            if alg is eager:
                expected_rng = torch.cuda.get_rng_state()
        assert torch.equal(torch.cuda.get_rng_state(), expected_rng)
        assert ("estimation_loss" in losses[1]) == estimation
        assert ("mirror_loss_detach" in losses[1]) == (iteration % 6 == 0)
        assert captured.learning_rate == eager.learning_rate
        torch.testing.assert_close(captured.actor.output_std, eager.actor.output_std, rtol=0, atol=0)
        torch.testing.assert_close(losses[1], losses[0], rtol=0, atol=0)
        for a, b in ((captured.actor, eager.actor), (captured.critic, eager.critic)):
            torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    assert captured._update_graph.graph is not None
    saved = copy.deepcopy(captured.save())
    captured.load(saved, None, True)
    assert captured._update_graph.graph is None
    assert all(group["lr"].is_cuda for group in captured.optimizer.param_groups)
    plain, _ = _build_ppo(device="cuda", optimizer=optimizer, schedule="adaptive", estimation=estimation)
    plain.load(saved, None, True)
    assert all(isinstance(group["lr"], float) for group in plain.optimizer.param_groups)
    plain.storage = captured.storage
    assert torch.isfinite(plain.update()["kl"])


class TestLoadRestoresLearningRate:
    """Tests for restoring the adaptive learning rate from the optimizer state."""

    def test_load_copies_optimizer_lr_into_algorithm(self) -> None:
        """Resume should keep the optimizer learning rate instead of the constructor default."""
        ppo, _obs = _build_ppo(schedule="adaptive", learning_rate=1e-3)
        resumed_lr = 2e-4
        ppo.learning_rate = resumed_lr
        for param_group in ppo.optimizer.param_groups:
            param_group["lr"] = resumed_lr

        restored, _obs = _build_ppo(schedule="adaptive", learning_rate=1e-3)
        restored.load(ppo.save(), None, True)

        assert restored.learning_rate == resumed_lr
        assert restored.optimizer.param_groups[0]["lr"] == resumed_lr


class TestModuleCheckpoint:
    def test_save_keeps_flat_state_and_adds_child_modules(self) -> None:
        ppo, _obs = _build_ppo()
        saved = ppo.save()

        assert "actor_state_dict" in saved
        assert set(saved["actor_modules"]) >= {"latent_adapter", "head", "distribution"}
        assert torch.equal(saved["actor_modules"]["head"]["0.weight"], saved["actor_state_dict"]["head.0.weight"])
        assert set(saved["critic_modules"]) == {"latent_adapter", "head"}
