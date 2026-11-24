import torch
from tensordict import TensorDict
from torch import nn
from z_rl.algorithms.shac import BatchedSHAC, SHAC, lambda_returns
from z_rl.env import ModelEnv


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

    def step(self, state, action, context):
        return state + action * self.gain


class Task:
    num_frames = 100
    max_episode_length = 100

    def observations(self, state, previous_action, context, frame):
        return TensorDict(dict(policy=state), batch_size=state.shape[:-1])

    def evaluate(self, state, frame, action, previous_action, context, anchor_state):
        obs = self.observations(state, action, context, frame)
        return obs, torch.zeros_like(frame, dtype=torch.float32), torch.zeros_like(frame, dtype=torch.float32)


def test_actor_gradient_flows_through_frozen_model_and_critic_bootstrap():
    actor, wm, critic = Actor(), Dynamics(), Critic()
    model_env = ModelEnv(wm, Task())
    alg = SHAC(actor, critic, model_env=model_env, horizon=3, actor_learning_rate=0.01, critic_epochs=0)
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
        def step(self, state, action, context):
            delta = self(action)
            assert delta.dtype == torch.bfloat16
            return state + delta

    class RewardTask(Task):
        def evaluate(self, state, frame, action, previous_action, context, anchor_state):
            obs = self.observations(state, action, context, frame)
            reward = action.squeeze(-1)
            return obs, reward, reward.sigmoid()

    def checked_returns(reward, done, values, *args):
        assert reward.dtype == done.dtype == values.dtype == torch.float32
        return lambda_returns(reward, done, values, *args)

    monkeypatch.setattr("z_rl.algorithms.shac.lambda_returns", checked_returns)
    actor, critic, dynamics = Network(1, 1), Network(1, 1), LinearDynamics(1, 1)
    alg = SHAC(actor, critic, dynamics, RewardTask(), horizon=3, critic_epochs=1, critic_minibatches=2,
               use_mixed_precision=True)
    metrics = alg.update(dict(state=torch.ones(4, 1), previous_action=torch.zeros(4, 1), wm_context=torch.zeros(4, 1),
                              frame=torch.zeros(4, dtype=torch.long), episode_step=torch.zeros(4, dtype=torch.long)))

    assert all(value.dtype == torch.float32 and value.isfinite() for value in metrics.values())
    for model in (actor, critic):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(p.grad is None for p in dynamics.parameters())


def test_lambda_returns_bootstrap_time_limit_but_not_failure():
    reward = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    done = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    values = torch.tensor([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]])
    target = lambda_returns(reward, done, values, gamma=0.9, lam=1.0)
    torch.testing.assert_close(target, torch.tensor([[2.8, 10.9], [2.0, 11.0]]))


def test_actor_gradient_through_rewards_soft_termination_and_mixed_bootstrap():
    class SoftTask(Task):
        def evaluate(self, state, goal, action, previous, context, anchor):
            obs = self.observations(state, action, context, goal)
            reward = action.squeeze(-1)
            return obs, reward, reward.sigmoid()

    actor = Actor()
    a = actor.action.detach().clone().requires_grad_()
    survive = 1 - a.sigmoid()
    one_step = a + survive * (1 + 0.5 * a)
    two_steps = a + survive * a + survive.square() * (1 + a)
    expected_grad, = torch.autograd.grad(-(one_step + two_steps) / 2, a)

    alg = SHAC(actor, Critic(), Dynamics(), SoftTask(), horizon=2, gamma=1.0, critic_epochs=0,
               max_grad_norm=10, max_grad_value=None)
    alg.update(dict(state=torch.ones(2, 1), previous_action=torch.zeros(2, 1), wm_context=torch.zeros(2, 1),
                    frame=torch.zeros(2, dtype=torch.long), frame_end=torch.tensor([1, 10]),
                    episode_step=torch.zeros(2, dtype=torch.long)))
    torch.testing.assert_close(actor.action.grad, expected_grad)


def test_mixed_clip_ends_bootstrap_once_and_never_advance_into_other_clips():
    class RecordingTask(Task):
        def __init__(self):
            self.frames = []

        def evaluate(self, state, frame, action, previous_action, context, anchor_state):
            self.frames.append(frame.clone())
            return super().evaluate(state, frame, action, previous_action, context, anchor_state)

    task = RecordingTask()
    alg = SHAC(Actor(), Critic(), Dynamics(), task, horizon=4, gamma=1.0, critic_epochs=0)
    result = alg.update(dict(
        state=torch.zeros(2, 1), previous_action=torch.zeros(2, 1), wm_context=torch.zeros(2, 1),
        frame=torch.tensor([0, 5]), frame_end=torch.tensor([1, 8]), episode_step=torch.zeros(2, dtype=torch.long),
    ))
    # First seed has one remaining transition, second has three; bootstrap exactly once.
    torch.testing.assert_close(result["actor"], torch.tensor(-0.1))
    assert torch.stack(task.frames).tolist() == [[0, 5], [0, 6], [0, 7], [0, 7]]


def test_lambda_returns_separates_failure_timeout_and_soft_termination():
    rewards = torch.tensor([[1., 1., 1.], [2., 2., 2.]])
    dones = torch.tensor([[0., 0., 0.], [1., 0., 0.25]])
    values = torch.tensor([[0., 0., 0.], [4., 4., 4.], [float("nan"), 8., 8.]])
    truncated = torch.tensor([[False, True, False], [True, False, False]])
    targets = lambda_returns(rewards, dones, values, gamma=0.5, lam=0.5, truncated=truncated)
    torch.testing.assert_close(targets, torch.tensor([[2.5, 3., 3.25], [2., 6., 5.]]))


def test_batched_shac_evaluates_once_with_the_correct_transition_anchors():
    evaluated = []

    class BatchTask(Task):
        def prepare_rollout(self, start, frames):
            return self.observations(start["state"], start["previous_action"], start["wm_context"], frames[0]), frames

        def dynamics_action(self, action, goal):
            return action

        def next_policy_observations(self, obs, state, action, context, frame, policy_goal):
            return self.observations(state, action, context, frame)

        def evaluate_rollout(self, states, anchors, actions, context, frames, policy_goals):
            evaluated.append((states, anchors, actions))
            observations = self.observations(states, actions, context, frames)
            rewards = (states[1:] - anchors).squeeze(-1)
            return observations, rewards, torch.zeros_like(rewards)

    alg = BatchedSHAC(Actor(), Critic(), Dynamics(), BatchTask(), horizon=3, gamma=1.0, critic_epochs=0)
    result = alg.update(dict(
        state=torch.zeros(2, 1), previous_action=torch.ones(2, 1), wm_context=torch.zeros(2, 1),
        frame=torch.tensor([0, 3]), frame_end=torch.tensor([1, 6]), episode_step=torch.zeros(2, dtype=torch.long),
    ))
    (states, anchors, actions), = evaluated
    torch.testing.assert_close(states.squeeze(-1), torch.tensor([[0., 0.], [.05, .05], [.05, .1], [.05, .15]]))
    torch.testing.assert_close(anchors.squeeze(-1), torch.tensor([[0., 0.], [0., .05], [0., .1]]))
    torch.testing.assert_close(actions[0], torch.ones(2, 1))
    torch.testing.assert_close(result["actor"], torch.tensor(-.2))


def test_shac_uses_model_env_schedule_without_a_motion_clip():
    class TimedEnv(ModelEnv):
        def rollout_schedule(self, start, horizon):
            goals = torch.tensor([[10, 20], [9, 18], [8, 16], [7, 14]])
            return goals, torch.tensor([[True, False], [False, True], [False, False]])

    class TimedTask(Task):
        def observations(self, state, previous_action, context, goal):
            seen.append(goal.tolist())
            return super().observations(state, previous_action, context, goal)

    seen = []
    alg = SHAC(Actor(), Critic(), model_env=TimedEnv(Dynamics(), TimedTask()), horizon=3, gamma=1.0, critic_epochs=0)
    result = alg.update(dict(state=torch.zeros(2, 1), previous_action=torch.zeros(2, 1), wm_context=torch.zeros(2, 1)))
    assert seen == [[10, 20], [10, 20], [9, 18], [8, 16]]
    torch.testing.assert_close(result["actor"], torch.tensor(-0.075))
