# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect simulator transitions, fit dynamics, then optimize the policy through the model.

The environment supplies the model-based task. The wrapper stores flat pre-reset
transitions in extras["model_based_transition"].
"""

from __future__ import annotations

import math
import os
import time
import torch
from copy import deepcopy
from tensordict import TensorDict

from z_rl.env import VecEnv
from z_rl.models.construction import build_model, init_head_weights
from z_rl.storage.window_replay import WindowReplayBuffer
from z_rl.utils import resolve_class
from z_rl.utils.cuda_graph import (
    GraphedUpdate,
    clip_grad_norm,
    graph_config,
    graph_state,
    make_capturable,
    set_learning_rate,
)
from z_rl.utils.logger import Logger
from z_rl.utils.onnx_export import export_to_onnx
from z_rl.utils.opt import build_optimizer


class ModelBasedRunner:
    """Collect real transitions, fit a world model, then update the policy in imagination."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the actor, and the training stack when a log directory is given."""
        self.env = env
        self.cfg = train_cfg
        self.device = device
        self.current_learning_iteration = 0
        self.sim_steps = 0
        self.world_model_updates = 0
        self.actor_updates = 0
        self.checkpoint_infos: dict = {}

        # Playing and exporting only need the actor.
        obs = env.get_observations().to(device)
        self.actor = self._build_model(obs, "actor", env.num_actions)
        self.training = log_dir is not None
        self.actor_ema = None
        self.logger = Logger(
            log_dir=log_dir,
            cfg=train_cfg,
            env_cfg=env.cfg,
            num_envs=env.num_envs,
            is_distributed=False,
            gpu_world_size=1,
            gpu_global_rank=0,
            device=device,
        )

        if not self.training:
            return
        if torch.device(device).type != "cuda":
            raise ValueError("ModelBasedRunner requires a CUDA training device")
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise ValueError("ModelBasedRunner currently supports one training process")

        # The critic and its simulator batch both include the dynamics context.
        obs = obs.set("wm_context", env.unwrapped.wm_context.to(device))
        self._build_training_stack(obs)
        self._configure_capture()

    def _build_model(self, obs: TensorDict, role: str, output_dim: int) -> torch.nn.Module:
        cfg = self.cfg[role]
        if role == "actor" and cfg.get("distribution_cfg") is not None:
            raise ValueError("ModelBasedRunner requires a deterministic actor for now (distribution_cfg=None)")
        model = build_model(cfg, obs, self.cfg["obs_groups"], role, output_dim, self.env, self.device)
        init_head_weights(model, cfg, role)
        return model

    def _build_training_stack(self, obs: TensorDict) -> None:
        """Build the critic, world model, replay buffer, and imagination algorithm."""
        cfg = self.cfg
        # if actor updates with ema
        self.actor_ema_decay = cfg.get("actor_ema_decay", 0.0)
        if self.actor_ema_decay:
            self.actor_ema = deepcopy(self.actor).requires_grad_(False).eval()
        # build critic
        self.critic = self._build_model(obs, "critic", 1)
        # build task: the env task for world model imagination
        self.task = self.env.unwrapped.task.to(self.device)
        # build world model
        self._build_world_model()

        # build replay buffer
        capacity = cfg["replay_buffer_steps"]
        if capacity < self.wm_cfg["window_length"]:
            raise ValueError("Replay capacity must cover the world-model window length")
        self.replay_buffer = WindowReplayBuffer(capacity, self.env.num_envs, self.device)
        self.collect_steps = cfg["collect_steps_per_iter"]
        if not isinstance(self.collect_steps, int) or self.collect_steps <= 0:
            raise ValueError("collect_steps_per_iter must be a positive integer")

        # decay learning rate
        self.lr_decay_iterations = cfg.get("lr_decay_iterations", 0)
        self.lr_min_factor = cfg.get("lr_min_factor", 0.03)
        if self.lr_decay_iterations < 0:
            raise ValueError(f"lr_decay_iterations must be a non-negative integer, got {self.lr_decay_iterations}")
        if not 0.0 <= self.lr_min_factor <= 1.0:
            raise ValueError(f"lr_min_factor must be in [0.0, 1.0], got {self.lr_min_factor}")

        # build algorithm: shac
        algorithm_class, kwargs = resolve_class(cfg["algorithm"])
        self.alg = algorithm_class(self.actor, self.critic, self.world_model, self.task, **kwargs)

    def _build_world_model(self) -> None:
        """Build the dynamics model and, when trainable, the optimizer used to train it."""
        model_class, model_cfg = resolve_class(self.cfg["world_model"])
        self.world_model = model_class(
            num_joints=self.task.num_joints,
            action_dim=self.env.num_actions,
            context_dim=self.task.context_dim,
            **model_cfg,
        ).to(self.device)
        self.wm_cfg = self.cfg["world_model_training"]
        self.wm_trainable = self.wm_cfg["trainable"]
        checkpoint_path = self.wm_cfg.get("checkpoint")
        if not self.wm_trainable and not checkpoint_path and not self.cfg.get("resume"):
            raise ValueError("A frozen world model needs a pretrained checkpoint or a training resume")
        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self._check_task_metadata(checkpoint)
            self.world_model.load_state_dict(checkpoint["world_model_state_dict"])

        self.world_model.requires_grad_(self.wm_trainable).train(self.wm_trainable)
        self.wm_optimizer = (
            build_optimizer(
                [self.world_model],
                learning_rate=self.wm_cfg["learning_rate"],
                optimizer=self.wm_cfg.get("optimizer", "adam"),
                use_muon=self.wm_cfg.get("use_muon", False),
                muon_adamw_weight_decay=0.0,
                weight_decay=self.wm_cfg.get("weight_decay", 0.0),
            )
            if self.wm_trainable
            else None
        )

    def _configure_capture(self) -> None:
        """Capture policy updates and, when trained, world-model updates."""
        self._prepare_capture_optimizers()

        # Define the world-model update function
        def update_world_model(window: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            """Take one world-model optimizer step."""
            loss = self.world_model.loss(window)
            self.wm_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm(self.world_model.parameters(), 1.0)
            self.wm_optimizer.step()
            return {"world_model": loss.detach()}

        self.world_model_graphed_update: GraphedUpdate | None = None
        if self.wm_trainable:
            self.world_model_graphed_update = GraphedUpdate(
                update_world_model,
                state=lambda: graph_state([self.world_model], [self.wm_optimizer]),
                config=lambda: graph_config([self.world_model], [self.wm_optimizer]),
            )

        modules = (self.actor, self.critic, self.world_model, self.task)
        self.policy_graphed_update = GraphedUpdate(
            self.alg.update,
            state=lambda: graph_state(modules, self._policy_optimizers),
            config=lambda: graph_config((self.alg, *modules), self._policy_optimizers),
        )

    def _prepare_capture_optimizers(self) -> None:
        """Make the active optimizers safe to record, before training and after loading."""
        if self.wm_optimizer is not None:
            self.wm_optimizer = make_capturable(self.wm_optimizer)
        self.alg.actor_optimizer = make_capturable(self.alg.actor_optimizer)
        self.alg.critic_optimizer = make_capturable(self.alg.critic_optimizer)
        self._policy_optimizers = (self.alg.actor_optimizer, self.alg.critic_optimizer)

    def _schedule_learning_rate(self, iteration: int) -> float:
        """Cosine-decay the world-model, actor, and critic learning rates together."""
        duration = self.lr_decay_iterations
        if duration == 0:
            return 1.0
        fraction = min(max(iteration, 0) / duration, 1.0)
        # Cosine decay (from 1 to 0.03 by default)
        factor = self.lr_min_factor + (1.0 - self.lr_min_factor) * 0.5 * (1.0 + math.cos(math.pi * fraction))
        schedules = [
            (self.alg.actor_optimizer, self.alg.actor_learning_rate),
            (self.alg.critic_optimizer, self.alg.critic_learning_rate),
        ]
        if self.wm_optimizer is not None:
            schedules.append((self.wm_optimizer, self.wm_cfg["learning_rate"]))
        for optimizer, base_learning_rate in schedules:
            for group in optimizer.param_groups:
                set_learning_rate(group, base_learning_rate * factor)
        self.alg.learning_rate = self.alg.actor_learning_rate * factor
        return factor


    @torch.no_grad()
    def collect(self, steps: int, obs: TensorDict) -> TensorDict:
        """Store simulator transitions in replay and return the latest observation."""
        for _ in range(steps):
            obs = obs.set("wm_context", self.env.unwrapped.wm_context.to(self.device))
            self.actor.update_normalization(obs)
            self.critic.update_normalization(obs)

            # Exploration noise stays outside the deterministic actor.
            action = self.actor(obs)
            action = action + torch.randn_like(action) * self.cfg["action_noise_std"]
            next_obs, reward, done, extras = self.env.step(action.to(self.env.device))

            transition = {key: value.to(self.device) for key, value in extras["model_based_transition"].items()}
            self.replay_buffer.add(transition)
            if self.wm_trainable:
                self.world_model.update_normalization(transition["state"], transition["action"], transition["wm_context"])
            self.logger.process_env_step(reward.to(self.device), done.to(self.device), extras)
            self.sim_steps += self.env.num_envs
            obs = next_obs.to(self.device)
        return obs


    def learn(self, num_learning_iterations: int) -> None:
        """Collect transitions, fit the world model, and update the actor and critic."""
        self.logger.init_logging_writer()
        self.actor.train()
        self.critic.train()

        # Fill the replay buffer before the first dynamics update.
        warmup_steps = max(self.cfg["warmup_steps"], self.wm_cfg["window_length"])
        obs = self.env.get_observations().to(self.device)
        obs = self.collect(max(warmup_steps - self.replay_buffer.size, 0), obs=obs)

        start_iteration = self.current_learning_iteration
        total_iterations = start_iteration + num_learning_iterations

        for iteration in range(start_iteration, total_iterations):
            self._schedule_learning_rate(iteration)

            # 1. Collect real transitions from the environment.
            start = time.perf_counter()
            obs = self.collect(self.collect_steps, obs=obs)
            collected_time = time.perf_counter()

            # 2. Fit the world model on replay windows.
            metrics = {}
            if self.world_model_graphed_update is not None:
                fields = getattr(self.world_model, "replay_fields", None)
                for _ in range(self.wm_cfg["updates_per_iteration"]):
                    window = self.replay_buffer.sample_windows(
                        self.wm_cfg["batch_size"], self.wm_cfg["window_length"], fields=fields
                    )
                    metrics.update(self.world_model_graphed_update(window))
                    self.world_model_updates += 1

            # 3. Update the actor and critic. Frozen models skip warmup.
            if not self.wm_trainable or iteration >= self.cfg["model_warmup_iterations"]:
                starts = self.replay_buffer.sample_starts(self.cfg["imagination_batch_size"])
                metrics.update(self.policy_graphed_update(starts))
                self.actor_updates += 1
                if self.actor_ema is not None:
                    self.update_actor_ema()

            self.current_learning_iteration = iteration + 1
            self.logger.log(
                it=iteration,
                start_it=start_iteration,
                total_it=total_iterations,
                collect_time=collected_time - start,
                learn_time=time.perf_counter() - collected_time,
                loss_dict=metrics,
                learning_rate=self.alg.learning_rate,
                collection_size=self.sim_steps - self.logger.tot_timesteps,
                training_counters={
                    "real_transitions": self.sim_steps,
                    "world_model_updates": self.world_model_updates,
                    "actor_updates": self.actor_updates,
                },
            )

            step = self.current_learning_iteration
            if step < total_iterations and step % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.logger.log_dir, f"model_{step}.pt"))

        # Save the final model after training.
        self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
        self.logger.stop_logging_writer()

    @torch.no_grad()
    def update_actor_ema(self) -> None:
        """Average actor parameters and copy the live buffers."""
        averaged = list(self.actor_ema.parameters())
        current = list(self.actor.parameters())
        torch._foreach_lerp_(averaged, current, 1 - self.actor_ema_decay)
        for averaged_buffer, live_buffer in zip(self.actor_ema.buffers(), self.actor.buffers()):
            averaged_buffer.copy_(live_buffer)

    def save(self, path: str, infos: dict | None = None) -> None:
        """Save the models and training state, then publish the checkpoint."""
        checkpoint = {
            "format_version": 1,
            "actor_state_dict": self._inference_actor().state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "world_model_state_dict": self.world_model.state_dict(),
            "actor_optimizer_state_dict": self.alg.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.alg.critic_optimizer.state_dict(),
            "world_model_optimizer_state_dict": self.wm_optimizer.state_dict() if self.wm_optimizer is not None else None,
            "iter": self.current_learning_iteration,
            "sim_steps": self.sim_steps,
            "world_model_updates": self.world_model_updates,
            "actor_updates": self.actor_updates,
            "cfg": self.cfg,
            "task_metadata": getattr(self.task, "metadata", {}),
            "infos": {**self.checkpoint_infos, **(infos or {})},
        }
        if self.actor_ema is not None:
            checkpoint["actor_training_state_dict"] = self.actor.state_dict()
        temporary = f"{path}.tmp"
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
        self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        """Restore the full training state or just the exported policy for inference."""
        if load_cfg is not None:
            raise NotImplementedError("ModelBasedRunner.load() does not support selective load_cfg")
        checkpoint = torch.load(path, map_location=map_location or self.device, weights_only=False)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Expected a ModelBasedRunner checkpoint")
        exported = checkpoint["actor_state_dict"]
        if self.training:
            self._check_task_metadata(checkpoint)
            self.policy_graphed_update.invalidate()
            if self.world_model_graphed_update is not None:
                self.world_model_graphed_update.invalidate()

            # EMA checkpoints export the average and store the live actor separately.
            self.actor.load_state_dict(checkpoint.get("actor_training_state_dict", exported), strict=strict)
            if self.actor_ema is not None:
                self.actor_ema.load_state_dict(exported, strict=strict)
            self.critic.load_state_dict(checkpoint["critic_state_dict"], strict=strict)
            self.world_model.load_state_dict(checkpoint["world_model_state_dict"], strict=strict)
            self.alg.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
            self.alg.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
            if self.wm_optimizer is not None:
                wm_opt_state = checkpoint.get("world_model_optimizer_state_dict")
                if wm_opt_state is None:
                    raise ValueError(
                        "Cannot resume trainable world model from a checkpoint without world_model_optimizer_state_dict"
                    )
                self.wm_optimizer.load_state_dict(wm_opt_state)
            self.world_model_updates = checkpoint["world_model_updates"] if self.wm_trainable else 0
            self.actor_updates = checkpoint["actor_updates"]
            self._prepare_capture_optimizers()
        else:
            self.actor.load_state_dict(exported, strict=strict)

        self.current_learning_iteration = checkpoint["iter"]
        self.sim_steps = checkpoint.get("sim_steps", 0)
        self.logger.tot_timesteps = self.sim_steps
        self.checkpoint_infos = checkpoint.get("infos") or {}
        return self.checkpoint_infos

    def _check_task_metadata(self, checkpoint: dict) -> None:
        """Reject a dynamics checkpoint whose task definition does not match this environment."""
        if checkpoint.get("task_metadata", {}) != getattr(self.task, "metadata", {}):
            raise ValueError("World-model task metadata differs (asset, state/context convention or control period)")

    def _inference_actor(self) -> torch.nn.Module:
        return self.actor_ema if self.actor_ema is not None else self.actor

    def get_inference_policy(self, device: str | None = None) -> torch.nn.Module:
        """Return the exported policy on the requested device."""
        return self._inference_actor().eval().to(device or self.device)

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        """Register a repository path whose git status should be logged."""
        self.logger.git_status_repos.append(repo_file_path)

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        """Export the inference actor to an ONNX file."""
        model = self._inference_actor().as_onnx(verbose=verbose).cpu().eval()
        os.makedirs(path, exist_ok=True)
        export_to_onnx(
            model,
            model.get_dummy_inputs(),
            os.path.join(path, filename),
            export_params=True,
            opset_version=18,
            verbose=verbose,
            input_names=model.input_names,
            output_names=model.output_names,
        )

    def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
        """Export the inference actor to a traced TorchScript file."""
        model = self._inference_actor().as_onnx(verbose=False).cpu().eval()
        os.makedirs(path, exist_ok=True)
        torch.jit.trace(model, model.get_dummy_inputs()).save(os.path.join(path, filename))
