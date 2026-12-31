# Z-RL

## Algorithms

- On-policy — `PPO`, `ComposablePPO`, `EncoderEstimationPPO`, `MoEPPO`
- Off-policy — `SAC`, `FlashSAC`, `RLPD`, `BTXRLPD`
- Teacher–student imitation — `Distillation`
- Differentiable policy optimization — `SHAC`, `NablaPO`

## Core and plugin layout

- `algorithms/` — losses and parameter updates
- `models/` — policies, critics and dynamics models
- `modules/` — reusable PyTorch components
- `runners/` — training loops, logging and checkpoints
- `storage/` — rollout buffers, replay and sampling
- `adaptor/` — map simulator APIs to `z_rl.env.VecEnv` to keep algorithms simulator-independent

Create directories as needed. Group related files into subpackages when a flat layout gets hard to scan.

## Development rules

- Plugins depend on `z_rl`. Keep task presets in the consuming project.
- Set `class_name="package.module:Class"` in the plugin's `rl_cfg.py`.
- Prefer `PPOLossSpec` for auxiliary losses and `LatentSpec` or `HeadSpec` for model changes. Reuse existing runners.
- Follow `adaptor/isaaclab/` for `TensorDict` observations, timeouts and symmetry.
- Follow `ruff.toml`, preserve tensor shapes, devices and checkpoint keys, and run focused tests.
