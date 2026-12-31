"""Per-subject alignment without labels.

Euclidean alignment (He and Wu, 2020):

    R_s = 1/N_s * sum_i LW(X_i X_i^T / L),    X~_i = R_s^(-1/2) X_i,

where LW is the Ledoit-Wolf estimate of the covariance of each window. The statistics of a training
subject come from the training clips; those of a test subject from its whole unlabeled session, which
makes the method transductive for the test subjects.
"""
from __future__ import annotations

import numpy as np


def lw_cov(X: np.ndarray) -> np.ndarray:
    """Vectorized Ledoit-Wolf covariance with ``assume_centered=True``, as
    ``sklearn.covariance.ledoit_wolf``. ``X``: (n, C, L) or (C, L); returns (n, C, C)."""
    X = np.asarray(X, dtype=np.float64)
    single = X.ndim == 2
    if single:
        X = X[None]
    n, C, L = X.shape
    emp = np.einsum("ncl,ndl->ncd", X, X) / L
    tr = np.einsum("ncc->n", emp)
    mu = tr / C
    X2 = X ** 2
    beta_ = np.einsum("ncl,ndl->n", X2, X2)                 # sum_ij sum_k x_ik^2 x_jk^2
    delta_ = np.einsum("ncd,ncd->n", emp, emp)              # ||emp||_F^2
    beta = (beta_ / L - delta_) / (C * L)
    delta = (delta_ - 2 * mu * tr + C * mu ** 2) / C
    beta = np.minimum(beta, delta)
    shrink = np.where(delta > 0, beta / np.where(delta > 0, delta, 1), 0.0)
    eye = np.eye(C)[None]
    out = (1 - shrink)[:, None, None] * emp + (shrink * mu)[:, None, None] * eye
    return out[0] if single else out


def inv_sqrtm(R: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((R + R.T) / 2)
    w = np.maximum(w, 1e-12 * max(w.max(), 1e-30))
    return (V * w ** -0.5) @ V.T


def ea_matrix(windows: np.ndarray) -> np.ndarray:
    """R_s^(-1/2) from the unlabeled windows (n, C, L) of one subject."""
    return inv_sqrtm(lw_cov(windows).mean(0))


def subject_windows(trials: np.ndarray, win_len: int) -> np.ndarray:
    """Non-overlapping windows of one subject: (n_clip, C, T) -> (n, C, win_len)."""
    n_clip, C, T = trials.shape
    k = T // win_len
    w = trials[:, :, :k * win_len].reshape(n_clip, C, k, win_len)
    return w.transpose(0, 2, 1, 3).reshape(-1, C, win_len)


def align_subject(trials: np.ndarray, method: str, win_len: int,
                  fit_trials: np.ndarray | None = None) -> np.ndarray:
    """Align all the trials (n_clip, C, T) of one subject.

    ``method`` is ``none``, ``ea`` (Euclidean alignment) or ``zscore`` (per-channel standardization).
    ``fit_trials`` are the trials on which the statistics are estimated (default: the same trials).
    """
    fit = trials if fit_trials is None else fit_trials
    if method == "none":
        return trials
    if method == "ea":
        W = ea_matrix(subject_windows(fit, win_len)).astype(np.float32)
        return np.einsum("cd,ndt->nct", W, trials).astype(np.float32)
    if method == "zscore":
        mu = fit.mean(axis=(0, 2), keepdims=True)
        sd = fit.std(axis=(0, 2), keepdims=True) + 1e-8
        return ((trials - mu) / sd).astype(np.float32)
    raise ValueError(method)
