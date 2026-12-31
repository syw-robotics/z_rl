"""Closed-loop rollout with independent clip and episode boundaries per row."""

from __future__ import annotations

import torch
from collections.abc import Callable
from tensordict import TensorDict
from torch import Tensor

from z_rl.env import DifferentiableEnv, Trajectory


def _step(
    env: DifferentiableEnv,
    actor: Callable[[TensorDict], Tensor],
    state: Tensor,
    obs: TensorDict,
    command: Tensor | TensorDict,
    next_command: Tensor | TensorDict,
    context: Tensor,
) -> tuple[Tensor, TensorDict, Tensor]:
    action = actor(obs)
    next_state = env.step(state, action, command, context)
    next_obs = env.observe(next_state, action, next_command, context, obs)
    return next_state, next_obs, action


_compiled_step = torch.compile(_step)


def rollout(
    env: DifferentiableEnv,
    actor: Callable[[TensorDict], Tensor],
    start: dict[str, Tensor],
    horizon: int,
    *,
    compile_step: bool = False,
) -> Trajectory:
    """Retain the terminal successor for bootstrapping, without crossing into the next episode."""
    state, context = start["state"], start["context"]
    obs, commands, truncated = env.prepare(start, horizon)

    # Count the transition that reaches the clip or episode boundary.
    steps = torch.arange(1, horizon + 1, device=state.device)[:, None]
    lengths = torch.where(truncated, steps, horizon).amin(0)
    has_next_step = steps < lengths

    # actions[t + 1] takes states[t] to states[t + 1]. The initial action predates the window.
    states = [state]
    actions = [start["previous_action"]]
    step = _compiled_step if compile_step else _step
    for t in range(horizon):
        next_state, obs, action = step(env, actor, state, obs, commands[t], commands[t + 1], context)
        states.append(next_state)
        actions.append(action)
        # Keep the terminal successor above, but never feed it into another transition.
        state = torch.where(has_next_step[t, :, None], next_state, state)

    return Trajectory(
        states=torch.stack(states),
        actions=torch.stack(actions),
        context=context.expand(horizon + 1, *context.shape),
        commands=commands,
        truncated=truncated,
        lengths=lengths,
    )
