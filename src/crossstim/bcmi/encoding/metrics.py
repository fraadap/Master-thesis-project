"""Encoding metrics: two-alternative forced choice and the per-participant summary of a model.

- 2AFC: ``corr(z_hat_i, z_i) > corr(z_hat_i, z_j)`` for pairs with a different piece, on quantities centered on the
  mean of the training rows of the fold; a tie counts 0.5 and a constant prediction has correlation 0 with
  everything, so the constant predictor is exactly at 0.5.
- Ridge regression with a single penalty chosen by inner cross-validation over the pieces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID = np.logspace(-3, 6, 19)


def _row_standardise(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=1, keepdim=True)
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-300)


def two_afc_centred(zhat_c: np.ndarray, z_c: np.ndarray, audio: np.ndarray, n_perm: int = 200, seed: int = 0,
                    device: str = "cuda", stratum: np.ndarray | None = None) -> dict:
    """2AFC on quantities already centered on the mean of the training rows of the fold.

    A tie ``corr(z_hat_i, z_i) == corr(z_hat_i, z_j)`` counts 0.5 and a constant prediction row (zero norm after
    centering) has correlation 0 with everything: the constant predictor is exactly 0.5. With ``stratum`` the candidates
    j are only those of the same stratum as i (phase and position in the trial); rows without candidates stay out of the
    mean.
    """
    n = len(z_c)
    if n < 3:
        return {"acc": float("nan"), "p": float("nan"), "n": n}

    def rs(x):
        x = x - x.mean(dim=1, keepdim=True)
        nrm = x.norm(dim=1, keepdim=True)
        return torch.where(nrm > 0, x / torch.where(nrm > 0, nrm, torch.ones_like(nrm)), torch.zeros_like(x))

    zh = rs(torch.as_tensor(zhat_c, dtype=torch.float64, device=device))
    zz = rs(torch.as_tensor(z_c, dtype=torch.float64, device=device))
    C = zh @ zz.T
    codes = np.unique(np.asarray(audio), return_inverse=True)[1]
    a = torch.as_tensor(codes, device=device)
    diff = a[:, None] != a[None, :]
    has = torch.ones(n, dtype=torch.bool, device=device)
    if stratum is not None:
        k = torch.as_tensor(np.unique(np.asarray(stratum), return_inverse=True)[1], device=device)
        diff &= k[:, None] == k[None, :]
        has = diff.any(dim=1)
    cnt = diff.sum(dim=1).clamp_min(1)

    def acc_for(perm: torch.Tensor) -> torch.Tensor:
        Cp = C[perm]
        own = Cp.gather(1, torch.arange(n, device=device)[:, None])
        score = (own > Cp).double() + 0.5 * (own == Cp).double()
        return ((score * diff).sum(dim=1) / cnt)[has].mean()

    obs = float(acc_for(torch.arange(n, device=device)))
    g = torch.Generator(device="cpu").manual_seed(seed)
    null = np.array([float(acc_for(torch.randperm(n, generator=g).to(device))) for _ in range(n_perm)])
    p = float((np.sum(null >= obs) + 1) / (n_perm + 1)) if n_perm else float("nan")
    return {"acc": obs, "p": p, "n": n, "null_median": float(np.median(null)) if n_perm else float("nan")}


@dataclass
class FoldTarget:
    tr: np.ndarray
    te: np.ndarray
    T_tr: torch.Tensor  # (n_tr, K, q)
    T_te: torch.Tensor
    d: int
    isc_train: np.ndarray


def lagged(dyn: np.ndarray) -> np.ndarray:
    """``(n, K, L, F)`` -> ``(n, K, L * F)``."""
    n, k, lags, f = dyn.shape
    return dyn.reshape(n, k, lags * f)


def standardise(
    F_tr: torch.Tensor, F_te: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mu = F_tr.reshape(-1, F_tr.shape[-1]).mean(dim=0)
    sd = F_tr.reshape(-1, F_tr.shape[-1]).std(dim=0).clamp_min(1e-12)
    return (F_tr - mu) / sd, (F_te - mu) / sd


def inner_audio_folds(audio: np.ndarray, n: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    ua = np.array(sorted(set(audio)))
    ua = ua[rng.permutation(len(ua))]
    fold = {a: i % n for i, a in enumerate(ua)}
    f = np.array([fold[a] for a in audio])
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n)]


def _ridge_parts(F: torch.Tensor, T: torch.Tensor):
    mu_f, mu_t = F.mean(dim=0), T.mean(dim=0)
    U, s, Vt = torch.linalg.svd(F - mu_f, full_matrices=False)
    return mu_f, mu_t, s, Vt, U.T @ (T - mu_t)


def ridge_predict(parts, F: torch.Tensor, alpha: float) -> torch.Tensor:
    mu_f, mu_t, s, Vt, UtT = parts
    return mu_t + ((F - mu_f) @ Vt.T) @ ((s / (s**2 + alpha))[:, None] * UtT)


def ridge_cv(F_tr: torch.Tensor, T_tr: torch.Tensor, audio_tr: np.ndarray, seed: int, grid: np.ndarray = GRID,
             n_inner: int = 3) -> tuple[float, bool, bool]:
    """Single penalty by inner cross-validation over the pieces (sum of squares over all outputs).

    Returns (penalty, at the lower edge, at the upper edge).
    """
    p, q = F_tr.shape[-1], T_tr.shape[-1]
    err = np.zeros(len(grid))
    for a, b in inner_audio_folds(audio_tr, n_inner, seed):
        ta, tb = torch.as_tensor(a, device=F_tr.device), torch.as_tensor(
            b, device=F_tr.device
        )
        parts = _ridge_parts(F_tr[ta].reshape(-1, p), T_tr[ta].reshape(-1, q))
        Fb, Tb = F_tr[tb].reshape(-1, p), T_tr[tb].reshape(-1, q)
        for i, al in enumerate(grid):
            err[i] += float(((ridge_predict(parts, Fb, al) - Tb) ** 2).sum())
    best = int(np.argmin(err))
    return float(grid[best]), best == 0, best == len(grid) - 1


def fit_ridge(
    F_tr, T_tr, F_te, audio_tr, seed, grid: np.ndarray = GRID
) -> tuple[torch.Tensor, dict]:
    alpha, lo, hi = ridge_cv(F_tr, T_tr, audio_tr, seed, grid)
    p, q = F_tr.shape[-1], T_tr.shape[-1]
    parts = _ridge_parts(F_tr.reshape(-1, p), T_tr.reshape(-1, q))
    pred = ridge_predict(parts, F_te.reshape(-1, p), alpha).reshape(
        F_te.shape[0], F_te.shape[1], q
    )
    return pred, {"alpha": alpha, "at_low": lo, "at_high": hi}


def course_r(pred: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Correlation over the K positions per presentation and component ``(n, q)``.

    A numerically constant course (variance at most 1e-24 times its mean square) has correlation exactly 0, so a constant
    or static predictor gives 0 without rounding residuals.
    """

    def centred(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = x - x.mean(dim=1, keepdim=True)
        ss = (c * c).sum(dim=1)
        flat = ss <= 1e-24 * (x * x).sum(dim=1).clamp_min(1e-300)
        return c, torch.where(flat, torch.zeros_like(ss), ss)

    a, sa = centred(pred)
    b, sb = centred(obs)
    den = torch.sqrt(sa * sb)
    num = (a * b).sum(dim=1)
    return torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(num))


def subject_metrics(pred: torch.Tensor, obs: torch.Tensor, mu_tr: torch.Tensor, subjects: np.ndarray, audio: np.ndarray,
                    isc: np.ndarray | None, afc: bool, n_perm: int = 0, seed: int = 0) -> pd.DataFrame:
    """One row per participant: mean r (components and presentations), r per component, R2, r/ISC and 2AFC."""
    r = course_r(pred, obs).cpu().numpy()
    rows = []
    for s in np.unique(subjects):
        m = np.flatnonzero(subjects == s)
        tm = torch.as_tensor(m, device=pred.device)
        sse = float(((obs[tm] - pred[tm]) ** 2).sum())
        sst = float(((obs[tm] - mu_tr) ** 2).sum())
        rc = r[m].mean(axis=0)
        row = {"subject": s, "n": len(m), "r": float(rc.mean()), "r2": 1 - sse / sst if sst > 0 else 0.0,
               **{f"r_c{c + 1}": float(v) for c, v in enumerate(rc)}}
        # r on the concatenated held-out patches of the participant (static and dynamic variation)
        pc, oc = pred[tm].reshape(-1, pred.shape[-1]), obs[tm].reshape(
            -1, obs.shape[-1]
        )
        row["r_concat"] = float(course_r(pc.unsqueeze(0), oc.unsqueeze(0)).mean())
        if isc is not None:
            row["r_norm"] = float(np.mean(rc / np.asarray(isc)[: len(rc)]))
        if afc:
            a = two_afc_centred((pred[tm] - mu_tr).reshape(len(m), -1).cpu().numpy(),
                                (obs[tm] - mu_tr).reshape(len(m), -1).cpu().numpy(), audio[m], n_perm, seed)
            row["afc"], row["afc_p"] = a["acc"], a["p"]
        rows.append(row)
    return pd.DataFrame(rows)
