from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from z_rl.env import ModelEnvTask
from z_rl.runners.model_based_runner import ModelBasedRunner


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class Env:
    num_envs = 4
    num_actions = 2
    device = "cpu"
    cfg = SimpleNamespace()

    @property
    def unwrapped(self):
        return self

    @property
    def task(self):
        raise AssertionError("Inference must not build the training task/FK")

    def get_observations(self):
        return TensorDict(dict(policy=torch.ones(4, 3)), batch_size=[4])


class ToyTask(ModelEnvTask):
    num_joints, context_dim, num_frames, max_episode_length = 2, 1, 20, 5
    metadata = dict(control_dt=0.02, state="toy")

    def observations(self, state, previous_action, context, frame):
        return TensorDict(dict(policy=state[..., 13:15], critic=state[..., 13:15]), batch_size=state.shape[:-1])

    def prepare_rollout(self, start, commands):
        return self.observations(start["state"], start["previous_action"], start["wm_context"], commands[0]), commands

    def dynamics_action(self, action, goal):
        return action

    def next_policy_observations(self, obs, state, action, wm_context, goal, policy_goal):
        return self.observations(state, action, wm_context, goal)

    def evaluate_rollout(self, states, anchors, actions, wm_context, commands, policy_goals):
        obs = self.observations(states, actions, wm_context, commands).set("wm_context", wm_context)
        rewards = -(states[1:, :, 13:15] - 0.2).square().sum(-1)
        dones = torch.zeros_like(commands[:-1], dtype=states.dtype)
        return obs, rewards, dones


class TrainingEnv(Env):
    def __init__(self):
        self.state = torch.zeros(4, 17)
        self.state[:, 6] = 1
        self.age = torch.zeros(4, dtype=torch.long)
        self.previous = torch.zeros(4, 2)
        self.wm_context = torch.zeros(4, 1)
        self._task = ToyTask()

    @property
    def task(self):
        return self._task

    def get_observations(self):
        return self.task.observations(self.state, self.previous, self.wm_context, self.age)

    def step(self, action):
        before = self.state.clone()
        nxt = before.clone()
        nxt[:, 13:15] += 0.05 * action
        done = self.age + 1 >= 5
        transition = dict(
            state=before,
            next_state=nxt,
            action=action,
            previous_action=self.previous.clone(),
            wm_context=self.wm_context,
            frame=self.age.clone(),
            episode_step=self.age.clone(),
            segment_end=done,
            terminated=torch.zeros_like(done),
            truncated=done,
        )
        self.state = torch.where(done[:, None], before * 0, nxt)
        self.state[:, 6] = 1
        self.previous = action
        self.age = torch.where(done, 0, self.age + 1)
        return self.get_observations(), torch.zeros(4), done, dict(model_based_transition=transition)


def training_cfg():
    return dict(
        actor=dict(class_name="z_rl.models:MLPModel", hidden_dims=[16], activation="elu", obs_normalization=True),
        critic=dict(class_name="z_rl.models:MLPModel", hidden_dims=[16], activation="elu", obs_normalization=True),
        obs_groups=dict(actor=["policy"], critic=["critic", "wm_context"]),
        world_model=dict(class_name="z_rl.models.dynamics:LocalResidualDynamics", hidden_dims=[16]),
        world_model_training=dict(
            learning_rate=0.001, window_length=2, batch_size=8, updates_per_iteration=1, trainable=True, checkpoint=None
        ),
        algorithm=dict(
            class_name="z_rl.algorithms.shac:SHAC",
            horizon=3,
            actor_learning_rate=0.001,
            critic_learning_rate=0.001,
            critic_epochs=1,
            critic_minibatches=1,
        ),
        replay_buffer_steps=8,
        imagination_batch_size=8,
        collect_steps_per_iter=2,
        warmup_steps=3,
        model_warmup_iterations=0,
        action_noise_std=0.1,
        lr_decay_iterations=10,
        save_interval=2,
        logger="tensorboard",
        num_steps_per_env=1,
    )


@requires_cuda
def test_training_resume_preserves_optimizer_cadence_and_frozen_pretrained_norm(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = training_cfg()
    cfg["world_model_training"]["updates_per_iteration"] = 3
    cfg["model_warmup_iterations"] = 1
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "first"), device="cuda")
    runner.learn(2)
    assert runner.logger.tot_timesteps == runner.sim_steps == 28
    runner.logger.writer.flush()
    events = EventAccumulator(str(tmp_path / "first")).Reload()
    for key, expected in (("real_transitions", [20, 28]), ("world_model_updates", [3, 6]), ("actor_updates", [0, 1])):
        assert [event.value for event in events.Scalars(f"Train/{key}")] == expected
    checkpoint = tmp_path / "first/model_2.pt"
    resumed = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "resumed"), device="cuda")
    resumed.load(checkpoint)
    assert resumed.current_learning_iteration == 2 and resumed.sim_steps == runner.sim_steps
    assert resumed.logger.tot_timesteps == runner.sim_steps
    assert resumed.alg.actor_optimizer.param_groups[0]["lr"] == runner.alg.actor_optimizer.param_groups[0]["lr"]
    resumed.learn(1)
    assert (resumed.sim_steps, resumed.world_model_updates, resumed.actor_updates) == (48, 9, 2)
    assert (tmp_path / "resumed/model_3.pt").is_file()
    cfg["world_model_training"].update(trainable=False, checkpoint=str(checkpoint))
    frozen = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "frozen"), device="cuda")
    assert frozen.world_model_graphed_update is None
    assert frozen.wm_optimizer is None
    before = {k: v.clone() for k, v in frozen.world_model.state_dict().items()}
    frozen.learn(1)
    assert (frozen.sim_steps, frozen.world_model_updates, frozen.actor_updates) == (20, 0, 1)
    for key, value in frozen.world_model.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_inference_load_needs_only_actor_and_no_replay_or_world_model(tmp_path):
    cfg = dict(
        actor=dict(class_name="z_rl.models:MLPModel", hidden_dims=[8], activation="elu", init_weights=None),
        obs_groups=dict(actor=["policy"], critic=["critic", "wm_context"]),
    )
    runner = ModelBasedRunner(Env(), cfg, device="cpu")
    path = tmp_path / "model.pt"
    torch.save(dict(format_version=1, actor_state_dict=runner.actor.state_dict(), iter=12, infos={}), path)
    policy = runner.get_inference_policy()
    before = policy(Env().get_observations()).detach().clone()
    runner.load(path)
    torch.testing.assert_close(before, policy(Env().get_observations()))
    assert not hasattr(runner, "replay_buffer") and not hasattr(runner, "world_model")
    assert runner.current_learning_iteration == 12


def test_onnx_export_matches_actor(tmp_path):
    import numpy as np
    import onnxruntime as ort

    cfg = dict(
        actor=dict(class_name="z_rl.models:MLPModel", hidden_dims=[8], activation="elu"),
        obs_groups=dict(actor=["policy"]),
    )
    runner = ModelBasedRunner(Env(), cfg)
    runner.export_policy_to_onnx(str(tmp_path))
    session = ort.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    x = np.array([[0.1, -0.2, 0.4]], dtype=np.float32)
    expected = runner.actor(TensorDict(dict(policy=torch.from_numpy(x)), batch_size=[1])).detach().numpy()
    np.testing.assert_allclose(session.run(None, {"obs": x})[0], expected, atol=1e-6)


@requires_cuda
def test_pretrained_model_rejects_incompatible_task_metadata(tmp_path):
    import pytest

    cfg = training_cfg()
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "first"), device="cuda")
    runner.save(tmp_path / "model.pt")
    cfg["world_model_training"]["checkpoint"] = str(tmp_path / "model.pt")
    env = TrainingEnv()
    env.task.metadata = dict(control_dt=0.04, state="toy")
    with pytest.raises(ValueError, match="task metadata"):
        ModelBasedRunner(env, cfg, str(tmp_path / "other"), device="cuda")


@requires_cuda
def test_ema_checkpoint_exports_average_and_resumes_live_weights(tmp_path):
    cfg = {**training_cfg(), "actor_ema_decay": 0.5}
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "train"), device="cuda")
    with torch.no_grad():
        for avg, live in zip(runner.actor_ema.parameters(), runner.actor.parameters()):
            avg.zero_()
            live.fill_(2.0)
        for avg, live in zip(runner.actor_ema.buffers(), runner.actor.buffers()):
            avg.zero_()
            live.fill_(4)
    runner.update_actor_ema()
    for value in runner.actor_ema.parameters():
        torch.testing.assert_close(value, torch.ones_like(value))
    for avg, live in zip(runner.actor_ema.buffers(), runner.actor.buffers()):
        torch.testing.assert_close(avg, live)
    checkpoint = tmp_path / "model.pt"
    runner.save(checkpoint)
    resumed = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "resume"), device="cuda")
    resumed.load(checkpoint)
    for live, expected in zip(resumed.actor.parameters(), runner.actor.parameters()):
        torch.testing.assert_close(live, expected)
    for avg, expected in zip(resumed.actor_ema.parameters(), runner.actor_ema.parameters()):
        torch.testing.assert_close(avg, expected)
    inference = ModelBasedRunner(TrainingEnv(), cfg)
    inference.load(checkpoint)
    obs = TrainingEnv().get_observations()
    torch.testing.assert_close(inference.get_inference_policy()(obs), runner.get_inference_policy(device="cpu")(obs))


@requires_cuda
def test_enabling_ema_on_an_existing_checkpoint_initializes_from_live_actor(tmp_path):
    cfg = training_cfg()
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "train"), device="cuda")
    checkpoint = tmp_path / "model.pt"
    runner.save(checkpoint)
    resumed = ModelBasedRunner(TrainingEnv(), {**cfg, "actor_ema_decay": 0.995}, str(tmp_path / "resume"), device="cuda")
    resumed.load(checkpoint)
    for avg, live in zip(resumed.actor_ema.state_dict().values(), resumed.actor.state_dict().values()):
        torch.testing.assert_close(avg, live)


@requires_cuda
def test_first_ema_update_copies_normalization_after_warmup(tmp_path):
    cfg = {**training_cfg(), "actor_ema_decay": 0.995}
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "train"), device="cuda")
    for avg, live in zip(runner.actor_ema.parameters(), runner.actor.parameters()):
        torch.testing.assert_close(avg, live)
    runner.collect(4, runner.env.get_observations().to(runner.device))
    runner.update_actor_ema()
    for avg, live in zip(runner.actor_ema.buffers(), runner.actor.buffers()):
        torch.testing.assert_close(avg, live)


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="PyTorch Muon required")
@requires_cuda
def test_resume_legacy_muon_checkpoint_with_named_optimizer(tmp_path):
    from z_rl.utils.opt import OptimizerGroup

    cfg = training_cfg()
    cfg["algorithm"]["use_muon"] = True
    cfg["world_model_training"]["use_muon"] = True
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "train"), device="cuda")
    for optimizer in (runner.alg.actor_optimizer, runner.alg.critic_optimizer, runner.wm_optimizer):
        assert isinstance(optimizer, OptimizerGroup)
        assert all(group["weight_decay"] == 0.0 for group in optimizer.param_groups)
    runner.learn(2)

    for section in ("algorithm", "world_model_training"):
        del cfg[section]["use_muon"]
        cfg[section]["optimizer"] = "muon_adamw"
    resumed = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "resume"), device="cuda")
    for optimizer in (resumed.alg.actor_optimizer, resumed.alg.critic_optimizer, resumed.wm_optimizer):
        assert all(group["weight_decay"] == 0.0 for group in optimizer.param_groups)
    assert any(group.get("betas") == (0.9, 0.95) for group in resumed.alg.actor_optimizer.param_groups)
    resumed.load(tmp_path / "train/model_2.pt")
    resumed.learn(1)
    assert resumed.current_learning_iteration == 3

    cfg["world_model_training"]["trainable"] = False
    cfg["resume"] = True
    frozen = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "frozen"), device="cuda")
    assert frozen.wm_optimizer is None
    frozen.load(tmp_path / "train/model_2.pt")
    assert all(not param.requires_grad for param in frozen.world_model.parameters())


def test_training_requires_cuda(tmp_path):
    with pytest.raises(ValueError, match="requires a CUDA training device"):
        ModelBasedRunner(TrainingEnv(), training_cfg(), str(tmp_path))


@requires_cuda
def test_collect_reuses_step_observations_across_steps(tmp_path):
    class CountingEnv(TrainingEnv):
        def __init__(self):
            super().__init__()
            self.obs_calls = 0
            self.in_step = False

        def get_observations(self):
            if not self.in_step:
                self.obs_calls += 1
            return super().get_observations()

        def step(self, action):
            self.in_step = True
            try:
                return super().step(action)
            finally:
                self.in_step = False

    env = CountingEnv()
    runner = ModelBasedRunner(env, training_cfg(), str(tmp_path), device="cuda")
    env.obs_calls = 0
    obs = env.get_observations().to(runner.device)
    obs = runner.collect(3, obs)
    assert env.obs_calls == 1
    runner.collect(3, obs)
    assert env.obs_calls == 1


@requires_cuda
def test_load_rejects_unsupported_load_cfg(tmp_path):
    runner = ModelBasedRunner(TrainingEnv(), training_cfg(), str(tmp_path), device="cuda")
    with pytest.raises(NotImplementedError, match="load_cfg"):
        runner.load(str(tmp_path / "unused.pt"), load_cfg={"actor": True})


@requires_cuda
def test_training_recaptures_world_model_and_policy_after_checkpoint_load(tmp_path):
    cfg = training_cfg()
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "train"), device="cuda")
    runner.learn(5)
    graphs = runner.world_model_graphed_update, runner.policy_graphed_update
    assert all(update.graph is not None for update in graphs)

    runner.load(tmp_path / "train/model_5.pt")
    assert all(update.graph is None for update in graphs)
    runner.learn(5)
    assert all(update.graph is not None for update in graphs)
    assert (tmp_path / "train/model_10.pt").is_file()


@requires_cuda
def test_learning_rate_schedule_cosine_and_min_factor(tmp_path):
    cfg = {**training_cfg(), "lr_decay_iterations": 10, "lr_min_factor": 0.1}
    runner = ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "cosine"), device="cuda")
    assert runner._schedule_learning_rate(0) == pytest.approx(1.0)
    assert runner._schedule_learning_rate(5) == pytest.approx(0.55)
    assert runner._schedule_learning_rate(10) == pytest.approx(0.1)
    assert runner._schedule_learning_rate(20) == pytest.approx(0.1)
    assert runner.alg.learning_rate == pytest.approx(cfg["algorithm"]["actor_learning_rate"] * 0.1)
    for optimizer, base_lr in (
        (runner.wm_optimizer, cfg["world_model_training"]["learning_rate"]),
        (runner.alg.actor_optimizer, cfg["algorithm"]["actor_learning_rate"]),
        (runner.alg.critic_optimizer, cfg["algorithm"]["critic_learning_rate"]),
    ):
        assert optimizer.param_groups[0]["lr"].item() == pytest.approx(base_lr * 0.1)

    zero_cfg = {**training_cfg(), "lr_decay_iterations": 0, "lr_min_factor": 0.1}
    zero_runner = ModelBasedRunner(TrainingEnv(), zero_cfg, str(tmp_path / "zero"), device="cuda")
    assert zero_runner._schedule_learning_rate(10) == pytest.approx(1.0)


@requires_cuda
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"lr_decay_iterations": -1}, "lr_decay_iterations"),
        ({"lr_min_factor": -0.1}, "lr_min_factor"),
        ({"lr_min_factor": 1.5}, "lr_min_factor"),
    ],
)
def test_learning_rate_schedule_validation(tmp_path, overrides, match):
    cfg = {**training_cfg(), **overrides}
    with pytest.raises(ValueError, match=match):
        ModelBasedRunner(TrainingEnv(), cfg, str(tmp_path / "invalid"), device="cuda")

