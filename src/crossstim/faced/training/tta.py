"""Per-subject batch normalization statistics at test time (BN-alpha).

The statistics of every batch normalization layer are re-estimated on the unlabeled windows of a test
subject and mixed with those learned in training:

    mu_test = a_n * mu_subject + (1 - a_n) * mu_train,    a_n = n / (n + n0),

and likewise for the variance. ``n0 = 0`` is a pure re-estimation (AdaBN). The value of ``n0`` is chosen on
the validation subjects. All the windows of the subject's session are used, which makes the method
transductive.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def bn_layers(model) -> list[nn.Module]:
    return [m for m in model.modules() if isinstance(m, BN_TYPES)]


def has_bn(model) -> bool:
    return len(bn_layers(model)) > 0


def get_stats(model):
    return [(m.running_mean.detach().clone(), m.running_var.detach().clone()) for m in bn_layers(model)]


def set_stats(model, stats):
    for m, (mu, var) in zip(bn_layers(model), stats):
        m.running_mean.copy_(mu)
        m.running_var.copy_(var)


def mix_stats(target, source, alpha: float):
    return [(alpha * mt + (1 - alpha) * ms, alpha * vt + (1 - alpha) * vs)
            for (mt, vt), (ms, vs) in zip(target, source)]


@torch.no_grad()
def estimate_stats(model, x: torch.Tensor, batch: int = 32):
    """Batch normalization statistics of the windows ``x`` (n, C, T): cumulative average of the batch
    statistics, with the layers in training mode (momentum None) and dropout off. ``model`` is not changed."""
    m = copy.deepcopy(model)
    m.eval()
    for bn in bn_layers(m):
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for i in range(0, len(x), batch):
        m(x[i:i + batch])
    return get_stats(m)


@torch.no_grad()
def bnalpha_predict(model, bank, device, n0_list=(0, 8, 32, 128)) -> dict:
    """Probabilities ``{"bnalpha_session_n0{n0}": (n_win, K)}`` aligned with the windows of ``bank``."""
    model = model.to(device).eval()
    src = get_stats(model)
    subj = bank.ws.subject
    out: dict[str, np.ndarray] = {}
    work = copy.deepcopy(model)
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        x, _ = bank.get(idx, device)
        prior = [(a.to(device), b.to(device)) for a, b in src]
        full = estimate_stats(model, x)
        for n0 in n0_list:
            set_stats(work, mix_stats(full, prior, len(idx) / (len(idx) + n0)))
            probs = torch.softmax(work(x).float(), 1).cpu().numpy()
            name = f"bnalpha_session_n0{n0}"
            if name not in out:
                out[name] = np.full((bank.n, probs.shape[1]), np.nan, dtype=np.float32)
            out[name][idx] = probs
    return out
