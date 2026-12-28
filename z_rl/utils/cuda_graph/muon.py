"""Muon with a device learning rate, imported only when capturing Muon."""

import torch
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


class TensorLRMuon(torch.optim.Muon):
    """Keep the learning rate on the device instead of reading it as a Python scalar."""

    _streams = ()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Captured Muon does not support closures")
        for group in self.param_groups:
            params, grads, buffers = [], [], []
            self._init_group(group, params, grads, buffers)
            # One small MLP weight matrix may leave much of the GPU idle. Each matrix has its
            # own gradient and momentum, so we can overlap updates on up to four reusable streams.
            if not self._streams and len(params) > 1 and params[0].is_cuda:
                self._streams = tuple(torch.cuda.Stream(device=params[0].device) for _ in range(min(4, len(params))))

            # Each stream must wait for gradient clipping. wait_stream orders GPU work without blocking the CPU.
            for stream in self._streams:
                stream.wait_stream(torch.cuda.current_stream(stream.device))

            # Assign matrices round-robin. Keep all operations for one matrix on the same stream.
            for i, (param, grad, buffer) in enumerate(zip(params, grads, buffers)):
                stream = self._streams[i % len(self._streams)] if self._streams else None
                with torch.cuda.stream(stream):
                    # Blend the gradient with momentum, then use Newton-Schulz iterations
                    # to approximately orthogonalize the update before applying the learning rate.
                    buffer.lerp_(grad, 1 - group["momentum"])
                    update = grad.lerp(buffer, group["momentum"]) if group["nesterov"] else buffer
                    update = _zeropower_via_newtonschulz(
                        update, group["ns_coefficients"], group["ns_steps"], group["eps"]
                    )
                    lr = _adjust_lr(group["lr"], group["adjust_lr_fn"], param.shape)
                    param.mul_(1 - group["lr"] * group["weight_decay"])
                    if isinstance(lr, torch.Tensor) and lr.dtype == torch.float64:
                        # Match the fused multiply-add of native Muon with a scalar alpha.
                        param.addcmul_(update.to(param.dtype), -lr.to(param.dtype))
                    else:
                        param.add_(-lr * update.to(param.dtype))

            # The next forward pass on the caller's stream must see every updated weight.
            for stream in self._streams:
                torch.cuda.current_stream(stream.device).wait_stream(stream)
