"""StableAdamW, the optimizer of the official REVE recipe.

Port of ``src/utils/stable_adamw.py`` of the REVE repository (commit 06a7059a; itself adapted from optimi
by Benjamin Warner, MIT License). The update is the one of the official ``foreach`` branch, written per
tensor without the private PyTorch helpers that change between versions. The parameters are in float32,
so the Kahan summation of the original (used only for float16 or bfloat16 weights) is never active.

Update of one parameter at step t, with debiased betas:

    m <- lerp(m, g, 1 - b1hat);  v <- b2hat * v + (1 - b2hat) * g^2
    lr_p = lr / max(1, sqrt(mean(g^2 / max(v, eps^2))))      (Adafactor-style stabilization)
    p <- p * (1 - lr_p * wd)                                  (decoupled weight decay)
    p <- p - lr_p * m / (sqrt(v) + eps)
"""
from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer


def debias_beta(beta: float, step: int) -> float:
    return (beta ** step - beta) / (beta ** step - 1)


class StableAdamW(Optimizer):
    def __init__(self, params, lr: float, betas=(0.9, 0.99), weight_decay: float = 1e-2, eps: float = 1e-6,
                 decouple_lr: bool = False, max_lr: float | None = None):
        if not 0.0 <= lr:
            raise ValueError(f"invalid lr: {lr}")
        defaults = {"lr": lr, "beta1": betas[0], "beta2": betas[1], "eps": eps, "weight_decay": weight_decay,
                    "decouple_lr": decouple_lr, "max_lr": max_lr if max_lr is not None else (lr if decouple_lr else None)}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            group["step"] = group.get("step", 0) + 1          # one counter per group, as in the original
            t = group["step"]
            beta1_comp = 1 - debias_beta(group["beta1"], t)
            beta2_hat = debias_beta(group["beta2"], t)
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in params:
                g = p.grad
                st = self.state[p]
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["eps_sq"] = torch.tensor(eps ** 2, dtype=p.dtype, device=p.device)
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.lerp_(g, beta1_comp)
                v.mul_(beta2_hat).addcmul_(g, g, value=1 - beta2_hat)
                r = g.pow(2).div_(torch.maximum(v, st["eps_sq"]))
                neg_lr = -lr / max(1.0, r.mean().sqrt().item())
                if wd != 0:
                    if group["decouple_lr"]:
                        p.mul_(1 + (neg_lr / group["max_lr"]) * wd)
                    else:
                        p.mul_(1 + neg_lr * wd)
                p.addcdiv_(m, v.sqrt().add_(eps), value=neg_lr)
        return loss
