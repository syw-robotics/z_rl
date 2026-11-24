"""Short-horizon actor-critic through learned, frozen dynamics."""

from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from z_rl.env import ModelEnv, ModelEnvTask
from z_rl.utils.cuda_graph import clip_grad_norm
from z_rl.utils.opt import build_optimizer


@contextmanager
def frozen(*modules):
    parameters = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    for parameter, _ in parameters:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, enabled in parameters:
            parameter.requires_grad_(enabled)


def lambda_returns(reward, done, values, gamma, lam, truncated=None):
    target = values[-1]
    targets = []
    for t in range(len(reward) - 1, -1, -1):
        continuation = (1 - lam) * values[t + 1] + lam * target
        if truncated is not None:
            continuation = torch.where(truncated[t], values[t + 1], continuation)
        target = reward[t] + gamma * torch.where(done[t] == 1, 0.0, (1 - done[t]) * continuation)
        targets.append(target)
    return torch.stack(targets[::-1])


class SHAC:
    """Short-horizon actor-critic through learned, frozen dynamics.
    The learned world model updates do not happen here, only frozen dynamics are used for rollours.

    Reference:
        - SHAC: https://arxiv.org/abs/2204.07137
        - SuperMimic: https://arxiv.org/pdf/2610.28480
    """
    def __init__(
        self,
        actor,
        critic,
        world_model=None,
        task: ModelEnvTask | None = None,
        horizon=32,
        gamma=0.99,
        lam=0.95,
        actor_learning_rate=2e-4,
        critic_learning_rate=2e-4,
        critic_epochs=5,
        critic_minibatches=4,
        max_grad_norm=1.0,
        max_grad_value=0.1,
        use_muon=False,  # Legacy override for optimizer="muon_adamw".
        optimizer="adam",
        actor_weight_decay=0.0,
        *,
        model_env: ModelEnv | None = None,
        use_mixed_precision: bool = False,
    ):
        self.actor, self.critic = actor, critic
        if model_env is None:
            if world_model is None or task is None:
                raise TypeError("SHAC requires model_env or both world_model and task")
            model_env = ModelEnv(world_model, task)
        self.model_env = model_env  # ModelEnv is a wrapper around the learned world model.
        self.horizon, self.gamma, self.lam = horizon, gamma, lam
        self.critic_epochs, self.critic_minibatches = critic_epochs, critic_minibatches
        self.max_grad_norm, self.max_grad_value = max_grad_norm, max_grad_value
        self.use_mixed_precision = use_mixed_precision

        # Separate optimizers for actor and critic.
        self.actor_optimizer = build_optimizer(
            [actor], learning_rate=actor_learning_rate, optimizer=optimizer, use_muon=use_muon,
            weight_decay=actor_weight_decay, muon_adamw_weight_decay=0.0,
        )
        self.critic_optimizer = build_optimizer(
            [critic], learning_rate=critic_learning_rate, optimizer=optimizer, use_muon=use_muon,
            weight_decay=0.0, muon_adamw_weight_decay=0.0,
        )
        for group in self.actor_optimizer.param_groups:
            if "betas" in group:
                group["betas"] = (0.9, 0.95)
        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate
        
        # Compile the imagine step, leaving rollout scheduling and replay outside.
        self.imagine_step = torch.compile(self._imagine_step)

    @property
    def world_model(self):
        return self.model_env.world_model

    @property
    def task(self):
        return self.model_env.task

    def capture_config(self):
        """CUDA graph capture configuration."""
        return (self.horizon, self.gamma, self.lam, self.critic_epochs, self.critic_minibatches,
                self.max_grad_norm, self.max_grad_value, self.use_mixed_precision)

    def _autocast(self, device):
        return torch.autocast(device.type, dtype=torch.bfloat16) if self.use_mixed_precision else nullcontext()

    def _imagine_step(self, state, obs, goal, previous_action, wm_context):
        """Imagine a step in the world model."""
        action = self.actor(obs)
        next_state, next_obs, reward, done = self.model_env.step(state, action, goal, previous_action, wm_context)
        return next_state, next_obs, reward, done, action

    def _rollout(self, start, goals, advance):
        """Return H+1 critic observations and H differentiable rewards and soft termination flags.

        advance[t] selects the samples whose next state feeds another valid step.
        """
        state, wm_context = start["state"], start["wm_context"]
        previous_action = start["previous_action"]
        obs = self.model_env.observations(state, previous_action, wm_context, goals[0])
        observations, rewards, dones = [obs.copy()], [], []
        for t in range(self.horizon):
            next_state, obs, reward, done, previous_action = self.imagine_step(
                state, obs, goals[t], previous_action, wm_context
            )
            observations.append(obs.copy())
            rewards.append(reward)
            dones.append(done)
            state = torch.where(advance[t, :, None], next_state, state)
        return torch.stack(observations), torch.stack(rewards), torch.stack(dones)

    def update(self, start):
        """Feed a starting state, rollout in imagination, update actor and critic."""
        goals, truncations = self.model_env.rollout_schedule(start, self.horizon)
        # Only the first truncation (or horizon end) bootstraps the actor.
        steps = torch.arange(1, self.horizon + 1, device=truncations.device)[:, None]
        terminal = torch.where(truncations, steps, self.horizon).amin(0)
        masks = steps <= terminal
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)

        # rollout with frozen dynamics and critic
        with frozen(self.world_model, self.critic):
            batch = torch.arange(terminal.shape[0], device=terminal.device)
            with self._autocast(terminal.device):
                obs, rewards, dones = self._rollout(start, goals, steps < terminal)
                bootstrap = self.critic(obs[terminal, batch]).squeeze(-1)
            if self.use_mixed_precision:
                rewards, dones, bootstrap = rewards.float(), dones.float(), bootstrap.float()
            survival = torch.ones_like(rewards[0])
            objective = torch.zeros_like(survival)
            for t in range(self.horizon):
                objective = objective + self.gamma**t * survival * rewards[t]
                survival = survival * (1 - dones[t])

                # Bootstrap when the rollout is truncated or reaches its horizon.
                objective = objective + self.gamma ** (t + 1) * survival * (terminal == t + 1) * bootstrap
                survival = survival * (~truncations[t])

            loss = -objective.mean()
            loss.backward()
            grad = clip_grad_norm(self.actor.parameters(), self.max_grad_norm)
            if self.max_grad_value is not None:
                nn.utils.clip_grad_value_(self.actor.parameters(), self.max_grad_value)
            self.actor_optimizer.step()

        with torch.no_grad():
            obs = obs.detach()
            rewards = rewards.detach()
            with self._autocast(terminal.device):
                values = self.critic(obs.flatten(0, 1)).squeeze(-1).unflatten(0, obs.batch_size)
            if self.use_mixed_precision:
                values = values.float()
            targets = lambda_returns(
                rewards, dones.detach(), values, self.gamma, self.lam, truncations
            ).flatten()
        value_loss = self._update_critic(obs[:-1].flatten(0, 1), targets, masks)
        return dict(
            actor=loss.detach(),
            critic=value_loss.detach(),
            actor_grad_norm=grad.detach(),
            imagined_reward=rewards.mean(),
            survival=survival.detach().mean(),
        )

    def _update_critic(self, inputs, targets, masks):
        # The first time step is always valid. Keep every minibatch nonempty
        # while padding each split to a shape that CUDA Graph can replay.
        minibatches = min(self.critic_minibatches, masks.shape[1])
        valid = masks.flatten()
        width = (valid.numel() + minibatches - 1) // minibatches
        slots = torch.arange(width, device=valid.device)
        count = valid.sum()
        quotient, remainder = count // minibatches, count % minibatches
        value_loss = targets.new_zeros(())
        for _ in range(self.critic_epochs):
            permutation = (torch.rand(valid.shape, device=valid.device) + (~valid) * 2).argsort()
            for i in range(minibatches):
                length = quotient + (i < remainder)
                begin = quotient * i + remainder.clamp_max(i)
                indices = permutation[(begin + slots).clamp_max(valid.numel() - 1)]
                with self._autocast(targets.device):
                    prediction = self.critic(inputs[indices]).squeeze(-1)
                error = (prediction - targets[indices]).square()
                value_loss = (error * (slots < length)).sum() / length
                self.critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                clip_grad_norm(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
        return value_loss


class BatchedSHAC(SHAC):
    """Advance policy and dynamics sequentially, then evaluate all transitions together.

    The task's prepare_rollout(start, goals) returns the first actor observation
    and H+1 policy goals. dynamics_action maps actor output to model input, and
    next_policy_observations builds the next actor input from the previous one.
    evaluate_rollout returns H+1 critic observations, H rewards and H soft done flags.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._heads = torch.compile(self._analytic_heads)

    def _analytic_heads(self, states, anchors, actions, context, goals, policy_goals):
        return self.task.evaluate_rollout(states, anchors, actions, context, goals, policy_goals)

    def _imagine_step(self, state, obs, goal, next_goal, context, next_policy_goal):
        action = self.actor(obs)
        next_state = self.world_model.step(state, self.task.dynamics_action(action, goal), context)
        next_obs = self.task.next_policy_observations(obs, next_state, action, context, next_goal, next_policy_goal)
        return next_state, next_obs, action

    def _rollout(self, start, goals, advance):
        state, context = start["state"], start["wm_context"]
        obs, policy_goals = self.task.prepare_rollout(start, goals)
        states, anchors, actions = [state], [], [start["previous_action"]]
        for t in range(self.horizon):
            anchors.append(state)
            next_state, obs, action = self.imagine_step(state, obs, goals[t], goals[t + 1], context, policy_goals[t + 1])
            states.append(next_state)
            actions.append(action)
            state = torch.where(advance[t, :, None], next_state, state)
        return self._heads(
            torch.stack(states), torch.stack(anchors), torch.stack(actions),
            context.expand(self.horizon + 1, *context.shape), goals, policy_goals,
        )

