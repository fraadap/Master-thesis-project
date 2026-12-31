"""Between-clip and within-clip agreement of predictions and ratings, and variance components.

The functions work on subjects x clips matrices: P is the trial-level prediction of a model, Z the rating
z-scored within subject. Leading batch dimensions (..., S, C) are accepted.

- ``resid_corr``: Pearson correlation between the two-way residuals of P and of Z (the subject x clip
  interaction), the measure of the individual deviation. A model that only recognizes the clip (P constant
  within a column) gives 0 by construction, and subject offsets do not count.
- ``within_clip``: P and Z centered within subject, Spearman correlation over subjects for every clip, Fisher
  mean weighted by n - 3.
- ``between_clip``: Spearman correlation between the clip means of P and of Z, the component that clip
  recognition can explain on seen clips.

Null distribution: permutation of the two-way residuals of the rating across subjects within every clip.
Confidence intervals: bootstrap that resamples subjects and clips independently (Owen, 2007).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

EPS = 1e-12


def resid2(M: np.ndarray) -> np.ndarray:
    return M - M.mean(-1, keepdims=True) - M.mean(-2, keepdims=True) + M.mean((-2, -1), keepdims=True)


def _pearson(a, b, axis):
    a = a - a.mean(axis, keepdims=True)
    b = b - b.mean(axis, keepdims=True)
    num = (a * b).sum(axis)
    den = np.sqrt((a * a).sum(axis) * (b * b).sum(axis))
    return np.where(den > EPS, num / np.maximum(den, EPS), 0.0)   # constant column -> 0


def resid_corr(P, Z):
    a, b = resid2(P), resid2(Z)
    return _pearson(a.reshape(*a.shape[:-2], -1), b.reshape(*b.shape[:-2], -1), -1)


def _fisher_mean(r, n, axis=-1):
    w = max(n - 3, 1)
    return np.tanh(np.mean(np.arctanh(np.clip(r, -0.999999, 0.999999)) * w, axis) / w)


def _centre(M):
    """Centering within subject, rounded: a constant column must not become numerical noise that the ranks
    would turn into a spurious correlation (a pure clip memorizer gives exactly 0)."""
    return np.round(M - M.mean(-1, keepdims=True), 9)


def within_clip(P, Z, method: str = "spearman"):
    Pc, Zc = _centre(P), _centre(Z)
    if method == "spearman":
        Pc, Zc = rankdata(Pc, axis=-2), rankdata(Zc, axis=-2)
    r = _pearson(Pc, Zc, -2)                              # (..., C): one correlation per clip
    return _fisher_mean(r, P.shape[-2])


def between_clip(P, Z):
    return _pearson(rankdata(np.round(P.mean(-2), 9), axis=-1), rankdata(np.round(Z.mean(-2), 9), axis=-1), -1)


def within_subject(P, Z):
    return _pearson(rankdata(np.round(P, 9), axis=-1), rankdata(np.round(Z, 9), axis=-1), -1).mean(-1)


METRICS = {"resid_corr": resid_corr, "within_clip": within_clip, "between_clip": between_clip,
           "within_subject": within_subject}


def all_metrics(P, Z) -> dict:
    return {k: float(f(P, Z)) for k, f in METRICS.items()}


def bootstrap_ci(P, Z, n: int = 2000, seed: int = 0, crossed: bool = True, metrics=None, batch: int = 200) -> dict:
    """95% percentile intervals. ``crossed``: subjects and clips resampled independently."""
    rng = np.random.default_rng(seed)
    S, C = P.shape
    metrics = metrics or list(METRICS)
    vals = {m: [] for m in metrics}
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        ri = rng.integers(0, S, (nb, S))
        ci = rng.integers(0, C, (nb, C)) if crossed else np.broadcast_to(np.arange(C), (nb, C))
        Pb = P[ri[:, :, None], ci[:, None, :]]
        Zb = Z[ri[:, :, None], ci[:, None, :]]
        for m in metrics:
            vals[m].append(np.atleast_1d(METRICS[m](Pb, Zb)))
    return {m: [float(np.nanpercentile(np.concatenate(v), 2.5)), float(np.nanpercentile(np.concatenate(v), 97.5))]
            for m, v in vals.items()}


def permute_resid_within_clip(Z: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """n replicates of Z with the two-way residuals permuted across subjects within every clip and re-centered
    by row: the row, column and grand means of the rebuilt rating equal those of Z."""
    E = resid2(Z)
    base = Z - E
    idx = np.argsort(rng.random((n, *Z.shape)), axis=1)              # one permutation per clip (column)
    Ep = np.take_along_axis(np.broadcast_to(E, (n, *Z.shape)), idx, axis=1)
    return base + Ep - Ep.mean(-1, keepdims=True)


def perm_test(P, Z, n: int = 5000, seed: int = 0, metrics=("resid_corr", "within_clip"), batch: int = 250) -> dict:
    """One-sided p (metric above the null) for a fixed model; the same permutations for all the metrics."""
    rng = np.random.default_rng(seed)
    obs = {m: float(METRICS[m](P, Z)) for m in metrics}
    ge = {m: 0 for m in metrics}
    null = {m: [] for m in metrics}
    for b0 in range(0, n, batch):
        nb = min(batch, n - b0)
        Zp = permute_resid_within_clip(Z, rng, nb)
        Pb = np.broadcast_to(P, Zp.shape)
        for m in metrics:
            v = METRICS[m](Pb, Zp)
            ge[m] += int((v >= obs[m] - 1e-12).sum())
            null[m].append(v)
    return {m: {"observed": obs[m], "p": (1 + ge[m]) / (1 + n), "null_mean": float(np.mean(np.concatenate(null[m]))),
                "null_p95": float(np.percentile(np.concatenate(null[m]), 95))} for m in metrics}


def anova2(Y: np.ndarray) -> dict:
    """Variance components of a subjects x clips table (crossed random effects, balanced design without
    replicates). The interaction cannot be separated from measurement error, so ``share_residual`` is an
    upper bound of the individual component."""
    S, C = Y.shape
    g = Y.mean()
    ms_s = C * ((Y.mean(1) - g) ** 2).sum() / (S - 1)
    ms_c = S * ((Y.mean(0) - g) ** 2).sum() / (C - 1)
    ms_e = (resid2(Y) ** 2).sum() / ((S - 1) * (C - 1))
    v_s, v_c, v_e = max((ms_s - ms_e) / C, 0.0), max((ms_c - ms_e) / S, 0.0), ms_e
    tot = v_s + v_c + v_e
    return {"var_subject": v_s, "var_clip": v_c, "var_residual": v_e,
            "share_subject": v_s / tot, "share_clip": v_c / tot, "share_residual": v_e / tot,
            # clips = targets, subjects = raters (Shrout and Fleiss, 1979)
            "icc2_1": (ms_c - ms_e) / (ms_c + (S - 1) * ms_e + S * (ms_s - ms_e) / C),
            "icc2_k": (ms_c - ms_e) / (ms_c + (ms_s - ms_e) / C)}
