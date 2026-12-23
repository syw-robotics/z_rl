"""IsaacLab configuration surface for the independent model-based runner."""

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from .rl_cfg import ZRlBaseRunnerCfg, ZRlMLPModelCfg


@configclass
class ZRlShacAlgorithmCfg:
    class_name: str = "z_rl.algorithms.shac:SHAC"
    optimizer: str = "adam"
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    actor_learning_rate: float = 2e-4
    actor_weight_decay: float = 0.0
    critic_learning_rate: float = 2e-4
    critic_epochs: int = 5
    critic_minibatches: int = 4
    max_grad_norm: float = 1.0
    max_grad_value: float = 0.1
    use_mixed_precision: bool = True
    """Use BF16 autocast in imagined rollouts and critic forwards, with FP32 returns and losses."""


@configclass
class ZRlLocalResidualDynamicsCfg:
    class_name: str = "z_rl.models.dynamics:LocalResidualDynamics"
    hidden_dims: list[int] = [2048, 2048, 2048]
    activation: str = "swish"
    layer_norm: Literal["pre_activation", "post_activation"] | None = "pre_activation"
    input_normalization: bool = True


@configclass
class ZRlWorldModelTrainingCfg:
    optimizer: str = "adam"
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    window_length: int = 8
    batch_size: int = 2048
    updates_per_iteration: int = 10
    checkpoint: str | None = None
    trainable: bool = True


@configclass
class ZRlModelBasedRunnerCfg(ZRlBaseRunnerCfg):
    class_name: str = "ModelBasedRunner"
    actor: ZRlMLPModelCfg = MISSING
    critic: ZRlMLPModelCfg = MISSING
    algorithm: ZRlShacAlgorithmCfg = ZRlShacAlgorithmCfg()
    world_model: ZRlLocalResidualDynamicsCfg = ZRlLocalResidualDynamicsCfg()
    world_model_training: ZRlWorldModelTrainingCfg = ZRlWorldModelTrainingCfg()
    replay_buffer_steps: int = 1000
    imagination_batch_size: int = 2048
    collect_steps_per_iter: int = 3
    action_noise_std: float = 0.1
    warmup_steps: int = 64
    model_warmup_iterations: int = 500
    actor_ema_decay: float = 0.0
    lr_decay_iterations: int = 250_000  # iter num that the learning rate cosine-decays from 1.0 to `lr_min_factor`
    lr_min_factor: float = 0.03  # final learning-rate multiplier at the end of cosine decay, in [0.0, 1.0]
    # Base runner compatibility; actual samples are counted from collection.
    num_steps_per_env: int = 1
