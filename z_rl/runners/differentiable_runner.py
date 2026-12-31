# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct training through differentiable dynamics, with actor-only playback."""

from __future__ import annotations

import os
import time
import torch
from tensordict import TensorDict

from z_rl.env import VecEnv
from z_rl.models.construction import build_model, init_head_weights
from z_rl.utils import resolve_callable, resolve_class
from z_rl.utils.logger import Logger
from z_rl.utils.onnx_export import export_to_onnx


class DifferentiableRunner:
    """Build the actor and logger once. Resolve the differentiable env only during training."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the actor, and the training stack when a log directory is given."""
        self.env = env
        self.cfg = train_cfg
        self.device = device
        self.current_learning_iteration = 0
        self.sim_steps = 0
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
            raise ValueError("DifferentiableRunner requires a CUDA training device")
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise ValueError("DifferentiableRunner currently supports one training process")

        self._build_training_stack(obs)

    def _build_model(self, obs: TensorDict, role: str, output_dim: int) -> torch.nn.Module:
        cfg = self.cfg[role]
        if role == "actor" and cfg.get("distribution_cfg") is not None:
            raise ValueError("DifferentiableRunner requires a deterministic actor for now (distribution_cfg=None)")
        model = build_model(cfg, obs, self.cfg["obs_groups"], role, output_dim, self.env, self.device)
        init_head_weights(model, cfg, role)
        return model

    def _build_training_stack(self, obs: TensorDict) -> None:
        self.task = resolve_callable(self.cfg["differentiable_env"])(self.env.unwrapped).to(self.device)
        algorithm, options = resolve_class(self.cfg["algorithm"])
        self.alg = algorithm(self.actor, self.task, horizon=self.cfg["num_steps_per_env"], **options)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Start each window at a fresh task reset, with no replay or model fitting."""
        self.logger.init_logging_writer()
        self.actor.train()
        first = self.current_learning_iteration
        end = first + num_learning_iterations
        for it in range(first, end):
            begin = time.perf_counter()
            with torch.no_grad():
                self.env.reset()
                start = self.task.start(self.env.unwrapped)
            ready = time.perf_counter()
            metrics = self.alg.update(start)
            self.current_learning_iteration = it + 1
            self.sim_steps += self.env.num_envs * self.cfg["num_steps_per_env"]
            self.logger.log(
                it=it,
                start_it=first,
                total_it=end,
                collect_time=ready - begin,
                learn_time=time.perf_counter() - ready,
                loss_dict=metrics,
                learning_rate=self.alg.learning_rate,
            )
            if (it + 1) % self.cfg["save_interval"] == 0 or it + 1 == end:
                self.save(os.path.join(self.logger.log_dir, f"model_{it + 1}.pt"))
        self.logger.stop_logging_writer()

    def save(self, path: str, infos: dict | None = None) -> None:
        """Save the policy, normalization, optimizer and training counters."""
        checkpoint = {
            "actor_state_dict": self.actor.state_dict(),
            "actor_optimizer_state_dict": self.alg.actor_optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "sim_steps": self.sim_steps,
            "infos": {**self.checkpoint_infos, **(infos or {})},
        }
        torch.save(checkpoint, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
        self.logger.save_model(path, self.current_learning_iteration)

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        """Restore training state or load only the inference actor."""
        if load_cfg is not None:
            raise NotImplementedError("DifferentiableRunner does not support selective load_cfg")
        checkpoint = torch.load(path, map_location=map_location or self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"], strict=strict)
        if self.training:
            self.alg.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.current_learning_iteration = checkpoint["iter"]
        self.sim_steps = self.logger.tot_timesteps = checkpoint["sim_steps"]
        self.checkpoint_infos = checkpoint["infos"]
        return self.checkpoint_infos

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
