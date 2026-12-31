"""Short-window policy optimization with simulator-gradient action targets."""

import torch
from tensordict import TensorDict
from torch import Tensor, nn

from z_rl.algorithms.rollout import rollout
from z_rl.env import DifferentiableEnv


def _clip_rows(grad: Tensor, multiplier: float) -> Tensor:
    """Discard invalid samples and clip to a multiple of the median nonzero row norm."""
    norm = grad.norm(dim=-1, keepdim=True)
    live = (norm > 0) & norm.isfinite()
    median = norm.masked_fill(~live, torch.nan).nanmedian()
    scale = (multiplier * median / norm.clamp_min(1e-30)).clamp_max(1)
    return torch.where(live, grad * scale, 0.0)


def action_targets(mean: Tensor, grad: Tensor, scale: Tensor, step_rms: float, clip: float) -> tuple[Tensor, Tensor]:
    """Take an ascent step with prescribed RMS in physical control units."""
    grad = _clip_rows(grad, clip)
    live = grad.ne(0).any(-1)
    count = live.sum().clamp_min(1) * grad.shape[-1]
    rms = ((grad * scale).square().sum() / count).sqrt()
    return mean + grad * (step_rms / rms.clamp_min(1e-15)), live


class NablaPO:
    """Regress a deterministic actor onto targets from one closed-loop BPTT window."""

    def __init__(
        self,
        actor: nn.Module,
        env: DifferentiableEnv,
        horizon: int,
        learning_rate: float = 2e-4,
        gamma: float = 0.99,
        step_rms: float = 0.03,
        clip: float = 3.0,
        action_noise: float = 0.1,
        regression_steps: int = 4,
    ) -> None:
        """Set the control-space target size and regression budget per window."""
        if horizon < 1 or regression_steps < 1 or step_rms <= 0 or clip <= 0:
            raise ValueError("NablaPO requires positive horizon, regression_steps, step_rms and clip.")
        self.actor, self.env = actor, env
        self.horizon, self.gamma = horizon, gamma
        self.step_rms, self.clip = step_rms, clip
        self.action_noise, self.regression_steps = action_noise, regression_steps
        self.learning_rate = learning_rate
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)

    def update(self, start: dict[str, Tensor]) -> dict[str, Tensor]:
        """Differentiate the return, then fit the policy at the original observations."""
        inputs, means, actions = [], [], []

        def policy(obs: TensorDict) -> Tensor:
            mean = self.actor(obs)
            # Limit feedback through future policy evaluations during BPTT.
            mean.register_hook(lambda g: _clip_rows(g, self.clip))
            action = mean + self.action_noise * torch.randn_like(mean)
            inputs.append(obs.detach())
            means.append(mean.detach())
            actions.append(action)
            return action

        traj = rollout(self.env, policy, start, self.horizon)
        _, reward, done = self.env.evaluate(traj)
        # The terminating transition still earns its reward. Truncation cuts all later gradients.
        discount = self.gamma * (1 - done.float()) * ~traj.truncated
        weights = torch.cat((torch.ones_like(discount[:1]), discount[:-1])).cumprod(0)
        objective = (reward * weights).sum(0)
        # Differentiate w.r.t. the actual nodes used by dynamics, before stacking.
        grad = torch.cat(torch.autograd.grad(objective.sum(), actions))
        scale = self.env.action_scale
        targets, live = action_targets(torch.cat(means), grad, scale, self.step_rms, self.clip)
        # Keep padding and invalid rows out of both regression and running moments.
        indices = live.nonzero().flatten()
        if not indices.numel():
            raise RuntimeError("NablaPO received no finite, nonzero action gradients.")

        obs = torch.cat(inputs)[indices]
        targets = targets[indices]
        for _ in range(self.regression_steps):
            loss = ((self.actor(obs) - targets) * scale).square().mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0, error_if_nonfinite=True)
            self.actor_optimizer.step()

        self.actor.update_normalization(obs)
        return {
            "actor": loss.detach(),
            "window_return": objective.detach().mean(),
            "action_grad_norm": grad[indices].norm(dim=-1).median(),
            "live_fraction": live.float().mean(),
        }
