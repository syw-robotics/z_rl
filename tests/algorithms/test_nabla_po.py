import torch
from tensordict import TensorDict
from torch import nn

from z_rl.algorithms.nabla_po import NablaPO, action_targets
from z_rl.algorithms.rollout import rollout
from z_rl.env import DifferentiableEnv


class Dynamics(nn.Module):
    def step(self, state, control, context):
        return state + control * context


class Env(DifferentiableEnv):
    action_scale = torch.tensor([2.0])

    def prepare(self, start, horizon):
        commands = torch.zeros(horizon + 1, 2)
        obs = TensorDict(dict(policy=start["state"]), [2])
        return obs, commands, torch.tensor([[True, False], [False, False]])

    def control(self, action, command):
        return action * self.action_scale

    def observe(self, state, action, command, context, obs):
        return TensorDict(dict(policy=state), [2])

    def evaluate(self, traj):
        reward = traj.states[1:].squeeze(-1)
        return TensorDict(dict(policy=traj.states), [3, 2]), reward, torch.zeros_like(reward)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.25]))

    def forward(self, obs):
        return obs["policy"] * self.weight

    def update_normalization(self, obs):
        assert not obs["policy"].requires_grad


def test_physical_rms_and_invalid_rows():
    grad = torch.tensor([[1.0], [1.0], [1000.0], [0.0], [float("inf")], [float("nan")]])
    target, live = action_targets(torch.zeros_like(grad), grad, 2.0, step_rms=0.03, clip=2)
    assert live.tolist() == [True, True, True, False, False, False]
    torch.testing.assert_close((target[live] * 2).square().mean().sqrt(), torch.tensor(0.03))
    torch.testing.assert_close(target[2], 2 * target[0])
    assert (target[~live] == 0).all()


def test_policy_update_uses_closed_loop_gradients_and_stops_at_truncation():
    actor, env = Actor(), Env(Dynamics())
    start = dict(state=torch.ones(2, 1), context=torch.ones(2, 1), previous_action=torch.zeros(2, 1))
    traj = rollout(env, actor, start, 2)
    torch.testing.assert_close(traj.states[:, 1, 0], torch.tensor([1.0, 1.5, 2.25]))
    alg = NablaPO(actor, env, 2, gamma=1, action_noise=0, regression_steps=1)
    result = alg.update(start)
    torch.testing.assert_close(result["window_return"], torch.tensor((1.5 + 1.5 + 2.25) / 2))
    torch.testing.assert_close(result["live_fraction"], torch.tensor(0.75))
    assert actor.weight > 0.25
