from unittest.mock import Mock

import pytest
import torch
from z_rl.utils.logger import Logger


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rollout_episode_order_and_partial_flush(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    logger = Logger(None, {"num_steps_per_env": 3}, {}, 3, False, 1, 0, device)
    logger.writer = Mock(spec=["add_scalar"])
    reward = torch.tensor([1.0, 2.0, 3.0], device=device)
    for step, done in enumerate([[0, 1, 0], [0, 0, 0], [1, 1, 0], [0, 0, 1]]):
        metrics = {"log": {"step": step, "sparse": reward}, "log_on_done": step == 1}
        logger.process_env_step(reward, torch.tensor(done, device=device), metrics)
    logger.log(0, 0, 1, 1.0, 1.0, {}, 0.01)
    assert list(logger.rewbuffer) == [2, 3, 4, 12]
    assert list(logger.lenbuffer) == [1, 3, 2, 4]
    assert logger.cur_reward_sum.tolist() == [1, 2, 0]
    assert logger.cur_episode_length.tolist() == [1, 1, 0]
    metrics = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
    assert metrics["Episode/step"].item() == pytest.approx(5 / 3)
    assert metrics["Episode/sparse"].item() == 2
