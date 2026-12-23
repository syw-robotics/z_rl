import pytest
import torch
from tensordict import TensorDict
from torch import nn
from z_rl.algorithms.shac import SHAC
from z_rl.env import ModelEnvTask


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.action = nn.Parameter(torch.tensor([0.1]))

    def forward(self, obs):
        return self.action.expand(obs.batch_size[0], 1)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.slope = nn.Parameter(torch.tensor([1.0]))

    def forward(self, obs):
        return self.slope * obs["policy"]


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.5))

    def step(self, state, action, wm_context):
        return state + action * self.gain


class Task(ModelEnvTask):
    num_joints = 1
    context_dim = 1
    num_frames = 100
    max_episode_length = 100

    def observations(self, state, previous_action, wm_context, goal):
        return TensorDict(dict(policy=state), batch_size=state.shape[:-1])

    def prepare_rollout(self, start, commands):
        obs = self.observations(start["state"], start["previous_action"], start["wm_context"], commands[0])
        return obs, commands

    def dynamics_action(self, action, goal):
        return action

    def next_policy_observations(self, obs, state, action, wm_context, goal, policy_goal):
        return self.observations(state, action, wm_context, goal)

    def evaluate_rollout(self, states, anchors, actions, wm_context, commands, policy_goals):
        observations = self.observations(states, actions, wm_context, commands)
        zeros = torch.zeros_like(commands[:-1], dtype=torch.float32)
        return observations, zeros, zeros


def test_model_env_task_is_abstract_module_base_class():
    class IncompleteTask(ModelEnvTask):
        def prepare_rollout(self, start, commands):
            return TensorDict(dict(policy=start["state"]), batch_size=start["state"].shape[:-1]), commands

    with pytest.raises(TypeError):
        IncompleteTask()

    task = Task()
    assert isinstance(task, nn.Module)
    assert task.capture_config() == (1, 1, 100)
    assert task.metadata == {}


def test_actor_gradient_flows_through_frozen_model_and_critic_bootstrap():
    actor, wm, critic = Actor(), Dynamics(), Critic()
    alg = SHAC(actor, critic, wm, Task(), horizon=3, actor_learning_rate=0.01, critic_epochs=0)
    assert alg.learning_rate == 0.01
    start = dict(
        state=torch.zeros(8, 1),
        previous_action=torch.zeros(8, 1),
        wm_context=torch.zeros(8, 1),
        frame=torch.zeros(8, dtype=torch.long),
        episode_step=torch.zeros(8, dtype=torch.long),
    )
    old = actor.action.clone()
    alg.update(start)
    assert actor.action > old  # reward is zero: only bootstrap can produce this gradient.
    assert wm.gain.grad is None and critic.slope.grad is None
    assert wm.gain.item() == 0.5 and critic.slope.item() == 1


def test_bf16_networks_with_fp32_returns_and_gradients(monkeypatch):
    class Network(nn.Linear):
        def forward(self, obs):
            output = super().forward(obs["policy"])
            assert output.dtype == torch.bfloat16
            return output

    class LinearDynamics(nn.Linear):
        def step(self, state, action, wm_context):
            delta = self(action)
            assert delta.dtype == torch.bfloat16
            return state + delta

    class RewardTask(Task):
        def evaluate_rollout(self, states, anchors, actions, wm_context, commands, policy_goals):
            obs = self.observations(states, actions, wm_context, commands)
            reward = actions[1:].squeeze(-1)
            return obs, reward, reward.sigmoid()

    actor, critic, dynamics = Network(1, 1), Network(1, 1), LinearDynamics(1, 1)
    alg = SHAC(actor, critic, dynamics, RewardTask(), horizon=3, critic_epochs=1, critic_minibatches=2)
    orig_lerp = torch.lerp
    lerp_dtypes = []

    def checked_lerp(input, end, weight):
        out = orig_lerp(input, end, weight)
        lerp_dtypes.append(out.dtype)
        return out

    monkeypatch.setattr(torch, "lerp", checked_lerp)
    metrics = alg.update(dict(state=torch.ones(4, 1), previous_action=torch.zeros(4, 1), wm_context=torch.zeros(4, 1),
                              frame=torch.zeros(4, dtype=torch.long), episode_step=torch.zeros(4, dtype=torch.long)))

    assert lerp_dtypes and all(dtype == torch.float32 for dtype in lerp_dtypes)
    assert all(value.dtype == torch.float32 and value.isfinite() for value in metrics.values())
    for model in (actor, critic):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(p.grad is None for p in dynamics.parameters())


def _capture_critic_targets(alg, obs_seq, rewards, dones, truncated):
    """Recover exact TD(lambda) targets via a single zero-initialized critic backward pass."""
    n = rewards.numel()
    idx = torch.arange(obs_seq.numel(), device=rewards.device).reshape(obs_seq.shape)
    obs = obs_seq.clone()
    obs["idx"] = idx

    class CaptureCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.pred = nn.Parameter(torch.zeros(n, device=rewards.device))

        def forward(self, batch):
            if torch.is_grad_enabled():
                return self.pred[batch["idx"]]
            return batch["policy"]

    critic = CaptureCritic()
    alg.critic = critic
    alg.critic_optimizer = torch.optim.SGD([critic.pred], lr=0.0)
    alg.critic_epochs = 1
    alg.critic_minibatches = 1
    alg.max_grad_norm = 1e6
    alg._update_critic(obs, rewards, dones, truncated, torch.ones_like(truncated, dtype=torch.bool))
    return (-0.5 * n * critic.pred.grad).reshape_as(rewards)


def test_gae_returns_bootstrap_time_limit_but_not_failure():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    dones = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    values = torch.tensor([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]])
    obs_seq = TensorDict(dict(policy=values[..., None]), batch_size=values.shape)
    truncated = torch.tensor([[False, False], [False, False]])

    alg = SHAC(Actor(), Critic(), Dynamics(), Task(), horizon=2, gamma=0.9, lam=1.0, critic_epochs=0)
    targets = _capture_critic_targets(alg, obs_seq, rewards, dones, truncated)
    torch.testing.assert_close(targets, torch.tensor([[2.8, 10.9], [2.0, 11.0]]))


def test_actor_gradient_through_rewards_soft_termination_and_mixed_bootstrap():
    class SoftTask(Task):
        def evaluate_rollout(self, states, anchors, actions, wm_context, commands, policy_goals):
            obs = self.observations(states, actions, wm_context, commands)
            reward = actions[1:].squeeze(-1)
            return obs, reward, reward.sigmoid()

    actor = Actor()
    a = actor.action.detach().clone().requires_grad_()
    survive = 1 - a.sigmoid()
    one_step = a + survive * (1 + 0.5 * a)
    two_steps = a + survive * a + survive.square() * (1 + a)
    expected_grad, = torch.autograd.grad(-(one_step + two_steps) / 2, a)

    alg = SHAC(actor, Critic(), Dynamics(), SoftTask(), horizon=2, gamma=1.0, critic_epochs=0,
               max_grad_norm=10, max_grad_value=None)
    metrics = alg.update(dict(state=torch.ones(2, 1), previous_action=torch.zeros(2, 1), wm_context=torch.zeros(2, 1),
                              frame=torch.zeros(2, dtype=torch.long), frame_end=torch.tensor([1, 10]),
                              episode_step=torch.zeros(2, dtype=torch.long)))
    torch.testing.assert_close(actor.action.grad, expected_grad)
    # Truncated samples should keep their survival probability at the truncation step.
    expected_survival = (survive + survive.square()) / 2
    torch.testing.assert_close(metrics["survival"], expected_survival.squeeze().detach())


def test_mixed_clip_ends_bootstrap_once_and_never_advance_into_other_clips():
    class RecordingTask(Task):
        def __init__(self):
            super().__init__()
            self.frames = None

        def evaluate_rollout(self, states, anchors, actions, wm_context, commands, policy_goals):
            self.frames = commands[:-1].clone()
            return super().evaluate_rollout(states, anchors, actions, wm_context, commands, policy_goals)

    task = RecordingTask()
    alg = SHAC(Actor(), Critic(), Dynamics(), task, horizon=4, gamma=1.0, critic_epochs=0)
    result = alg.update(dict(
        state=torch.zeros(2, 1), previous_action=torch.zeros(2, 1), wm_context=torch.zeros(2, 1),
        frame=torch.tensor([0, 5]), frame_end=torch.tensor([1, 8]), episode_step=torch.zeros(2, dtype=torch.long),
    ))
    # First seed has one remaining transition, second has three; bootstrap exactly once.
    torch.testing.assert_close(result["actor"], torch.tensor(-0.1))
    assert task.frames.tolist() == [[0, 5], [0, 6], [0, 7], [0, 7]]


def test_gae_returns_separates_failure_timeout_and_soft_termination():
    rewards = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
    dones = torch.tensor([[0., 0., 0.], [1., 0., 0.25]])
    values = torch.tensor([[0., 0., 0.], [4., 4., 4.], [float("nan"), 8., 8.]])
    truncated = torch.tensor([[False, True, False], [True, False, False]])
    obs_seq = TensorDict(dict(policy=values[..., None]), batch_size=values.shape)

    alg = SHAC(Actor(), Critic(), Dynamics(), Task(), horizon=2, gamma=0.5, lam=0.5, critic_epochs=0)
    targets = _capture_critic_targets(alg, obs_seq, rewards, dones, truncated)
    torch.testing.assert_close(targets, torch.tensor([[2.5, 3., 3.25], [2., 6., 5.]]))


def test_shac_evaluates_once_with_the_correct_transition_anchors():
    evaluated = []

    class BatchTask(Task):
        def evaluate_rollout(self, states, anchors, actions, wm_context, commands, policy_goals):
            evaluated.append((states, anchors, actions))
            observations = self.observations(states, actions, wm_context, commands)
            rewards = (states[1:] - anchors).squeeze(-1)
            return observations, rewards, torch.zeros_like(rewards)

    alg = SHAC(Actor(), Critic(), Dynamics(), BatchTask(), horizon=3, gamma=1.0, critic_epochs=0)
    result = alg.update(dict(
        state=torch.zeros(2, 1), previous_action=torch.ones(2, 1), wm_context=torch.zeros(2, 1),
        frame=torch.tensor([0, 3]), frame_end=torch.tensor([1, 6]), episode_step=torch.zeros(2, dtype=torch.long),
    ))
    (states, anchors, actions), = evaluated
    torch.testing.assert_close(states.squeeze(-1), torch.tensor([[0., 0.], [.05, .05], [.05, .1], [.05, .15]]))
    torch.testing.assert_close(anchors.squeeze(-1), torch.tensor([[0., 0.], [0., .05], [0., .1]]))
    torch.testing.assert_close(actions[0], torch.ones(2, 1))
    torch.testing.assert_close(result["actor"], torch.tensor(-.2))


def test_shac_uses_task_rollout_schedule_override():
    seen = []

    class ScheduledTask(Task):
        def rollout_schedule(self, start, horizon):
            commands = torch.tensor([[10, 20], [9, 18], [8, 16], [7, 14]])
            return commands, torch.tensor([[True, False], [False, True], [False, False]])

        def next_policy_observations(self, obs, state, action, wm_context, goal, policy_goal):
            seen.append(goal.tolist())
            return super().next_policy_observations(obs, state, action, wm_context, goal, policy_goal)

        def prepare_rollout(self, start, commands):
            seen.append(commands[0].tolist())
            return super().prepare_rollout(start, commands)

    alg = SHAC(Actor(), Critic(), Dynamics(), ScheduledTask(), horizon=3, gamma=1.0, critic_epochs=0)
    result = alg.update(dict(state=torch.zeros(2, 1), previous_action=torch.zeros(2, 1), wm_context=torch.zeros(2, 1)))
    assert seen == [[10, 20], [9, 18], [8, 16], [7, 14]]
    torch.testing.assert_close(result["actor"], torch.tensor(-0.075))
