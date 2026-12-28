# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import datetime
import git
import os
import pathlib
import statistics
import torch
import warnings
from collections import deque

import z_rl
from z_rl.utils.log_writers import LogWriter
from z_rl.utils.utils import resolve_callable, resolve_class

# Plain-string logger names kept for old configs. Dict configs pass class_name directly.
_LOGGER_ALIASES = {
    "trackio": ("TrackioLogWriter", "trackio_project"),
    "comet": ("CometLogWriter", "comet_project"),
    "neptune": ("NeptuneLogWriter", "neptune_project"),
    "wandb": ("WandbLogWriter", "wandb_project"),
    "swanlab": ("SwanLabLogWriter", "swanlab_project"),
}
# These writers use one step axis, so wall-clock series are omitted.
_ITERATION_STEP_LOGGERS = {"WandbLogWriter", "SwanLabLogWriter", "CometLogWriter", "TrackioLogWriter"}


class Logger:
    """Logger to save the learning metrics to different logging services."""

    def __init__(
        self,
        log_dir: str | None,
        cfg: dict,
        env_cfg: dict | object,
        num_envs: int,
        is_distributed: bool,
        gpu_world_size: int,
        gpu_global_rank: int,
        device: str,
    ) -> None:
        """Initialize buffers and logging state for a training run."""
        self.log_dir = log_dir
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.num_envs = num_envs
        self.gpu_world_size = gpu_world_size
        self.device = device
        self.git_status_repos = [z_rl.__file__]
        self.tot_timesteps = 0
        self.tot_time = 0
        self.writer = None
        self.logger_type: str | None = None

        # Create buffers
        self.ep_extras = []
        # Checking for finished episodes in Python would make the CPU wait for CUDA at every step.
        # Buffer per-step snapshots on the device and transfer rewards and lengths together at rollout end.
        self._episodes = []
        self.rewbuffer = deque(maxlen=100)
        self.lenbuffer = deque(maxlen=100)
        self.cur_reward_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.cur_episode_length = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # Decide whether to disable logging
        # Note: We only log from the process with rank 0 (main process)
        self.disable_logs = is_distributed and gpu_global_rank != 0

    def init_logging_writer(self) -> None:
        """Initialize the logging writer and save the code state."""
        if self.log_dir is not None and not self.disable_logs:
            logger_cfg = self.cfg.get("logger", "tensorboard")
            self.logger_type = logger_cfg["class_name"] if isinstance(logger_cfg, dict) else logger_cfg.lower()

            if self.logger_type in _LOGGER_ALIASES:
                class_name, project_key = _LOGGER_ALIASES[self.logger_type]
                warnings.warn(
                    f"cfg['logger'] = {self.logger_type!r} is deprecated. "
                    f"Use {{'class_name': {class_name!r}, 'project_name': ...}} instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                writer_class = resolve_callable(class_name)
                self.logger_type = class_name
                self.writer = writer_class(log_dir=self.log_dir, project_name=self.cfg.get(project_key))
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            elif isinstance(logger_cfg, dict):
                writer_class, writer_cfg = resolve_class(logger_cfg)
                self.writer = writer_class(log_dir=self.log_dir, **writer_cfg)  # type: ignore[arg-type]
            else:
                assert self.logger_type is not None
                writer_class = resolve_callable(self.logger_type)
                self.writer = writer_class(log_dir=self.log_dir)  # type: ignore[arg-type]
        else:
            self.writer = None

        # Save code state
        files_to_upload = self._store_code_state()

        # Upload configuration and code state to external logging service if supported.
        if isinstance(self.writer, LogWriter):
            self.writer.store_config(self.env_cfg, self.cfg)
            for path in files_to_upload:
                self.writer.save_file(path)

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict,
    ) -> None:
        """Add metrics from the environment step to the buffers."""
        if self.writer is not None:
            # Update rewards and episode length
            self.cur_reward_sum += rewards
            self.cur_episode_length += 1

            done_mask = dones.reshape(-1) > 0
            # torch.stack copies the totals before the in-place reset clears them for finished environments.
            self._episodes.append(torch.stack((done_mask, self.cur_reward_sum, self.cur_episode_length)))
            self.cur_reward_sum.masked_fill_(done_mask, 0)
            self.cur_episode_length.masked_fill_(done_mask, 0)
            if not done_mask.is_cuda or len(self._episodes) >= self.cfg.get("num_steps_per_env", 1):
                self._flush_episodes()

            # Filter per-environment metrics with the same done mask.
            ep_info = extras.get("episode", extras.get("log"))
            log_on_done = bool(extras.get("log_on_done"))
            if ep_info is not None and (not log_on_done or done_mask.any()):
                if log_on_done:
                    env_ids = done_mask.nonzero(as_tuple=False)[:, 0]
                    scales = extras.get("log_scale", {})
                    ep_info = {
                        key: value.index_select(0, env_ids.to(value.device)).detach().reshape(-1) * scales.get(key, 1.0)
                        for key, value in ep_info.items()
                    }
                self.ep_extras.append(ep_info)

    def _flush_episodes(self) -> None:
        if self._episodes:
            # Preserve completion order by step, then environment. Only the newest entries fit in the deques.
            steps = torch.cat(self._episodes, dim=1)
            finished = steps[1:, steps[0] > 0]
            rewards, lengths = finished[:, -self.rewbuffer.maxlen :].tolist()
            self.rewbuffer.extend(rewards)
            self.lenbuffer.extend(lengths)
            self._episodes.clear()

    def log(
        self,
        it: int,
        start_it: int,
        total_it: int,
        collect_time: float,
        learn_time: float,
        loss_dict: dict,
        learning_rate: float,
        action_std: torch.Tensor | None = None,
        print_minimal: bool = False,
        width: int = 80,
        pad: int = 40,
        collection_size: int | None = None,
        training_counters: dict[str, int] | None = None,
    ) -> None:
        """Log the training metrics to the logging service and print them to the console.

        If videos are available, they are uploaded to the logging service as well.
        """
        if self.writer is not None:
            self._flush_episodes()
            if collection_size is None:
                collection_size = self.cfg["num_steps_per_env"] * self.num_envs * self.gpu_world_size
            iteration_time = collect_time + learn_time
            self.tot_timesteps += collection_size
            self.tot_time += iteration_time

            # Log episode extras
            extras_string = ""
            if self.ep_extras:
                # Iterate over all keys in first-seen order while removing duplicates.
                ep_extra_keys = dict.fromkeys(k for ep_info in self.ep_extras for k in ep_info)
                for key in ep_extra_keys:
                    # Preserve floating-point means for integer metrics.
                    values = [torch.empty(0, device=self.device)]
                    # Iterate over all steps
                    for ep_info in self.ep_extras:
                        # Handle missing, scalar, and zero dimensional tensors
                        if key not in ep_info:
                            continue
                        if not isinstance(ep_info[key], torch.Tensor):
                            ep_info[key] = torch.Tensor([ep_info[key]])
                        if len(ep_info[key].shape) == 0:
                            ep_info[key] = ep_info[key].unsqueeze(0)
                        values.append(ep_info[key].to(self.device))
                    value = torch.cat(values).mean()
                    if "/" in key:
                        self.writer.add_scalar(key, value, it)  # type: ignore
                        extras_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""
                    else:
                        self.writer.add_scalar("Episode/" + key, value, it)  # type: ignore
                        extras_string += f"""{f"Mean episode {key}:":>{pad}} {value:.4f}\n"""

            # Log losses
            for key, value in loss_dict.items():
                self.writer.add_scalar(f"Loss/{key}", value, it)
            self.writer.add_scalar("Loss/learning_rate", learning_rate, it)

            # Log std
            if action_std is not None:
                self.writer.add_scalar("Policy/mean_std", action_std.mean().item(), it)

            # Log performance
            fps = int(collection_size / (collect_time + learn_time))
            self.writer.add_scalar("Perf/total_fps", fps, it)
            self.writer.add_scalar("Perf/collection_time", collect_time, it)
            self.writer.add_scalar("Perf/learning_time", learn_time, it)

            # Log rewards and episode length
            if len(self.rewbuffer) > 0:
                self.writer.add_scalar("Train/mean_reward", statistics.mean(self.rewbuffer), it)
                self.writer.add_scalar("Train/mean_episode_length", statistics.mean(self.lenbuffer), it)
                if self.logger_type not in _ITERATION_STEP_LOGGERS:
                    self.writer.add_scalar(
                        "Train/mean_reward/time", statistics.mean(self.rewbuffer), int(self.tot_time)
                    )
                    self.writer.add_scalar(
                        "Train/mean_episode_length/time", statistics.mean(self.lenbuffer), int(self.tot_time)
                    )

            # Print to console
            log_string = f"""{"#" * width}\n"""
            log_string += f"""\033[1m{f" Learning iteration {it}/{total_it} ".center(width)}\033[0m \n\n"""

            # Print run name if provided
            run_name = self.cfg.get("run_name")
            log_string += f"""{"Run name:":>{pad}} {run_name}\n""" if run_name else ""

            if training_counters:
                for name, count in training_counters.items():
                    self.writer.add_scalar(f"Train/{name}", count, it)
                    label = name.replace("_", " ").capitalize() + ":"
                    log_string += f"{label:>{pad}} {count}\n"
            else:
                log_string += f"""{"Total steps:":>{pad}} {self.tot_timesteps} \n"""

            # Print performance
            log_string += (
                f"""{"Steps per second:":>{pad}} {fps:.0f} \n"""
                #  f"""{"Collection time:":>{pad}} {collect_time:.3f}s \n"""
                #  f"""{"Learning time:":>{pad}} {learn_time:.3f}s \n"""
            )

            # Print losses
            for key, value in loss_dict.items():
                log_string += f"""{f"Mean {key} loss:":>{pad}} {value:.4f}\n"""

            # Print rewards and episode length
            if len(self.rewbuffer) > 0:
                log_string += f"""{"Mean reward:":>{pad}} {statistics.mean(self.rewbuffer):.2f}\n"""
                log_string += f"""{"Mean episode length:":>{pad}} {statistics.mean(self.lenbuffer):.2f}\n"""

            # Print std
            if action_std is not None:
                log_string += f"""{"Mean action std:":>{pad}} {action_std.mean().item():.2f}\n"""

            # Print episode extras
            if not print_minimal:
                log_string += extras_string

            # Print footer
            done_it = it + 1 - start_it
            remaining_it = total_it - start_it - done_it
            eta = self.tot_time / done_it * remaining_it
            log_string += (
                f"""{"-" * width}\n"""
                f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s <{collect_time:.2f}s + {learn_time:.2f}s>\n"""
                f"""{"Time elapsed:":>{pad}} {datetime.timedelta(seconds=int(self.tot_time))}\n"""
                f"""{"ETA:":>{pad}} {datetime.timedelta(seconds=int(eta))}\n"""
            )
            print(log_string)

            # Upload available videos to external logging service if supported.
            if isinstance(self.writer, LogWriter):
                for video in pathlib.Path(self.log_dir).rglob("*.mp4"):  # type: ignore
                    self.writer.save_video(video, it)

            # Clear extras buffer
            self.ep_extras.clear()

    def save_model(self, path: str, it: int) -> None:
        """Save the model to external logging services if specified."""
        if isinstance(self.writer, LogWriter):
            self.writer.save_model(path, it)

    def stop_logging_writer(self) -> None:
        """Stop the logging writer."""
        if isinstance(self.writer, LogWriter):
            self.writer.stop()

    def _store_code_state(self) -> list[str]:
        """Store the current git diff of the code repositories involved in the experiment."""
        files_to_upload = []
        if self.log_dir is not None and not self.disable_logs:
            git_log_dir = os.path.join(self.log_dir, "git")
            os.makedirs(git_log_dir, exist_ok=True)
            # Iterate over all repositories to log
            for repository_file_path in self.git_status_repos:
                try:
                    repo = git.Repo(repository_file_path, search_parent_directories=True)
                    t = repo.head.commit.tree
                    commit_hash = repo.head.commit.hexsha
                except Exception:
                    print(f"Could not find git repository in {repository_file_path}. Skipping.")
                    continue
                # Get the name of the repository
                repo_name = pathlib.Path(repo.working_dir).name
                diff_file_name = os.path.join(git_log_dir, f"{repo_name}.diff")
                # Check if the diff file already exists
                if os.path.isfile(diff_file_name):
                    continue
                # Write the diff file
                print(f"Storing git diff for '{repo_name}' in: {diff_file_name}")
                with open(diff_file_name, "x", encoding="utf-8") as f:
                    content = (
                        f"--- git commit ---\n{commit_hash}\n\n\n"
                        f"--- git status ---\n{repo.git.status()} \n\n\n"
                        f"--- git diff ---\n{repo.git.diff(t)}"
                    )
                    f.write(content)
                # Add the file path to the list of files to be uploaded
                files_to_upload.append(diff_file_name)
        return files_to_upload
