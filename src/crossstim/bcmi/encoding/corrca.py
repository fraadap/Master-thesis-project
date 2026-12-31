"""PCA, mean course and correlated component analysis for the EEG tokens over time.

Notation: ``Y (n_pres, K, d)`` courses of the presentations over the K patch positions; every presentation has a
participant ``s``, an alignment group ``g`` (piece) and a stratum. A unit is a pair (participant, group); repeated
presentations of a unit are averaged only in the between-participant terms.

Correlated component analysis on pairs (Parra et al. 2018; equivalent to reliable components analysis) uses the
groups with at least two participants, each group with the same weight: ``R_w`` is the mean over groups of the mean
over participants of the covariance of a single unit, ``R_b`` the mean over groups of the cross covariance between
units of different participants; the within-participant covariance is shrunk with the Ledoit-Wolf intensity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Structure:
    """Integer codes of the presentations (same length as ``Y``)."""

    subject: np.ndarray
    group: np.ndarray
    stratum: np.ndarray

    def subset(self, idx: np.ndarray) -> Structure:
        return Structure(self.subject[idx], self.group[idx], self.stratum[idx])


@dataclass
class PCA:
    mean: torch.Tensor  # (D,)
    components: torch.Tensor  # (D, d) orthonormal columns, decreasing variance
    variance: torch.Tensor  # (d,)

    def transform(self, X: torch.Tensor, d: int | None = None) -> torch.Tensor:
        W = self.components if d is None else self.components[:, :d]
        return (X - self.mean) @ W


def fit_pca(X: torch.Tensor, d_max: int) -> PCA:
    """Exact PCA (``eigh`` of the covariance in float32, deterministic) on ``X (n, D)``."""
    n, D = X.shape
    mean = X.mean(dim=0)
    C = (X.T @ X) / n - torch.outer(mean, mean)
    w, V = torch.linalg.eigh(C)
    k = min(d_max, D)
    order = torch.argsort(w, descending=True)[:k]
    V = V[:, order]
    # sign convention: largest absolute loading positive
    s = torch.sign(V.gather(0, V.abs().argmax(dim=0, keepdim=True)))
    return PCA(mean=mean, components=V * s, variance=w[order])


def unit_codes(st: Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unit of every presentation, group of every unit, participant of every unit)."""
    keys = np.stack([st.subject, st.group], axis=1)
    uk, unit = np.unique(keys, axis=0, return_inverse=True)
    return unit.ravel(), uk[:, 1], uk[:, 0]


def unit_means(Y: torch.Tensor, unit: np.ndarray, n_units: int) -> tuple[torch.Tensor, torch.Tensor]:
    u = torch.as_tensor(unit, device=Y.device)
    S = torch.zeros((n_units, *Y.shape[1:]), dtype=Y.dtype, device=Y.device).index_add_(0, u, Y)
    cnt = torch.zeros(n_units, dtype=Y.dtype, device=Y.device).index_add_(0, u, torch.ones_like(u, dtype=Y.dtype))
    return S / cnt.view(-1, *([1] * (Y.dim() - 1))), cnt


def mean_course(Y: torch.Tensor, st: Structure, n_strata: int) -> torch.Tensor:
    """Mean course across pieces per stratum and position ``(n_strata, K, d)``.

    For every stratum only its presentations are used: mean of the units per group, then mean over the groups (every
    piece with the same weight). The same piece can appear in two strata (first segment in one trial, second in another).
    """
    M = torch.zeros((n_strata, *Y.shape[1:]), dtype=Y.dtype, device=Y.device)
    for s in range(n_strata):
        idx = np.flatnonzero(st.stratum == s)
        if not len(idx):
            continue
        sub = st.subset(idx)
        unit, ug, _ = unit_codes(sub)
        U, _ = unit_means(Y[torch.as_tensor(idx, device=Y.device)], unit, len(ug))
        gk, g_of_u = np.unique(ug, return_inverse=True)
        G, _ = unit_means(U, g_of_u, len(gk))
        M[s] = G.mean(dim=0)
    return M


def subtract_course(Y: torch.Tensor, st: Structure, M: torch.Tensor) -> torch.Tensor:
    return Y - M[torch.as_tensor(st.stratum, device=Y.device)]


@dataclass
class CorrCA:
    V: torch.Tensor  # (d, q) unmixing
    isc_train: torch.Tensor  # (q,) generalised eigenvalues
    shrinkage: float
    A: torch.Tensor  # (d, q) forward model (Haufe)


def _ledoit_wolf(Xs: torch.Tensor) -> float:
    """Ledoit-Wolf (2004) shrinkage intensity for centered samples ``Xs (n, d)``."""
    n, d = Xs.shape
    S = Xs.T @ Xs / n
    mu = torch.trace(S) / d
    d2 = ((S - mu * torch.eye(d, dtype=S.dtype, device=S.device)) ** 2).sum() / d
    b2 = ((Xs**2).sum(dim=1) ** 2).sum() / n**2 - (S**2).sum() / n
    b2 = torch.clamp(b2 / d, min=0.0)
    return float(torch.clamp(b2 / d2, max=1.0)) if d2 > 0 else 1.0


def pair_covariances(Y: torch.Tensor, st: Structure) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(R_w, R_b, samples for the shrinkage) on the groups with at least two participants, equal weight per group."""
    K = Y.shape[1]
    unit, ug, _ = unit_codes(st)
    n_sub = np.bincount(np.unique(ug, return_inverse=True)[1])
    gk = np.unique(ug)
    keep_g = set(gk[n_sub >= 2])
    keep_p = np.array([ug[u] in keep_g for u in unit])
    if not keep_p.any():
        raise ValueError("no group with at least two subjects")
    Yk = Y[torch.as_tensor(np.flatnonzero(keep_p), device=Y.device)]
    st_k = st.subset(np.flatnonzero(keep_p))
    unit, ug, _ = unit_codes(st_k)
    g_idx, g_of_u = np.unique(ug, return_inverse=True)
    G = len(g_idx)
    n_g = np.bincount(g_of_u).astype(float)  # subjects per group
    m_u = np.bincount(unit).astype(float)  # presentations per unit
    alpha = 1.0 / (G * n_g[g_of_u[unit]] * m_u[unit] * K)
    a = torch.as_tensor(np.sqrt(alpha), dtype=Y.dtype, device=Y.device)
    Zw = (Yk * a.view(-1, 1, 1)).reshape(-1, Y.shape[2])
    R_w = Zw.T @ Zw
    U, _ = unit_means(Yk, unit, len(ug))
    S, _ = unit_means(U, g_of_u, G)
    S = S * torch.as_tensor(n_g, dtype=Y.dtype, device=Y.device).view(
        -1, 1, 1
    )  # group sums
    beta = 1.0 / (G * K * n_g * (n_g - 1))
    bt = torch.as_tensor(np.sqrt(beta), dtype=Y.dtype, device=Y.device)
    Sb = (S * bt.view(-1, 1, 1)).reshape(-1, Y.shape[2])
    Ub = (U * bt[torch.as_tensor(g_of_u, device=Y.device)].view(-1, 1, 1)).reshape(
        -1, Y.shape[2]
    )
    R_b = Sb.T @ Sb - Ub.T @ Ub
    R_b = (R_b + R_b.T) / 2
    return R_w, R_b, Yk.reshape(-1, Y.shape[2])


def fit_corrca(Y: torch.Tensor, st: Structure, q: int = 10) -> CorrCA:
    """Correlated components on ``Y`` (already centered and without the mean course), in float64."""
    Y = Y.double()
    R_w, R_b, samples = pair_covariances(Y, st)
    d = R_w.shape[0]
    delta = _ledoit_wolf(samples - samples.mean(dim=0))
    R_ws = (1 - delta) * R_w + delta * torch.trace(R_w) / d * torch.eye(d, dtype=Y.dtype, device=Y.device)
    L = torch.linalg.cholesky(R_ws)
    Li = torch.linalg.solve_triangular(L, torch.eye(d, dtype=Y.dtype, device=Y.device), upper=False)
    lam, Q = torch.linalg.eigh(Li @ R_b @ Li.T)
    order = torch.argsort(lam, descending=True)[: min(q, d)]
    V = Li.T @ Q[:, order]
    V = V / torch.sqrt((V * (R_w @ V)).sum(dim=0, keepdim=True)).clamp_min(1e-30)
    A = R_w @ V @ torch.linalg.inv(V.T @ R_w @ V)
    s = torch.sign(A.gather(0, A.abs().argmax(dim=0, keepdim=True)))
    return CorrCA(V=V * s, isc_train=lam[order], shrinkage=delta, A=A * s)


def _design(X: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """Intercept plus regressors standardized with mean ``mu`` and SD ``sd``."""
    one = torch.ones((X.shape[0], 1), dtype=X.dtype, device=X.device)
    return torch.cat([one, (X - mu) / sd], dim=1)


def _subject_course(
    A: torch.Tensor, stratum: np.ndarray, fit_rows: np.ndarray
) -> torch.Tensor:
    """Mean course of the participant per stratum and position ``(n_strata, K, r)`` from the rows ``fit_rows``.

    Simple mean of the presentations; strata without rows take the mean over all strata.
    """
    n_strata = int(stratum.max()) + 1
    overall = A[torch.as_tensor(fit_rows, device=A.device)].mean(dim=0)
    out = overall.expand(n_strata, *overall.shape).clone()
    for k in range(n_strata):
        r = fit_rows[stratum[fit_rows] == k]
        if len(r):
            out[k] = A[torch.as_tensor(r, device=A.device)].mean(dim=0)
    return out


def residualise(Y: torch.Tensor, R: torch.Tensor, subject: np.ndarray, fit_idx: np.ndarray, cols: list[int] | None = None,
                stratum: np.ndarray | None = None) -> torch.Tensor:
    """Residuals of ``Y (n, K, d)`` on the regressors ``R (n, K, r)`` (columns ``cols``), per participant.

    The coefficients are fitted on the presentations ``fit_idx`` of the participant and applied to all its
    presentations. With ``stratum``, the coefficients are fitted on the deviations from the mean course of the
    participant per stratum and position (of ``Y`` and of ``R``, both from the fitting rows) and only the projection of
    the kinematic deviations ``(R - course) B`` is subtracted: the common course is not absorbed by the coefficients and
    the trajectory of the cursor, shared across participants for the same piece, is not injected into the residuals.
    Without ``stratum``: OLS with intercept on the raw values.
    """
    Rc = (R if cols is None else R[..., cols]).double()
    out = Y.clone()
    fit = np.zeros(len(subject), bool)
    fit[fit_idx] = True
    for s in np.unique(subject):
        rows = np.flatnonzero(subject == s)
        frows = rows[fit[rows]]
        if len(frows) == 0:
            continue
        tr = torch.as_tensor(rows, device=Y.device)
        Ys, Rs = Y[tr].double(), Rc[tr]
        loc = np.flatnonzero(fit[rows])
        if stratum is not None:
            st_s = stratum[rows]
            Ys = (
                Ys
                - _subject_course(Ys, st_s, loc)[torch.as_tensor(st_s, device=Y.device)]
            )
            Rs = (
                Rs
                - _subject_course(Rs, st_s, loc)[torch.as_tensor(st_s, device=Y.device)]
            )
        tl = torch.as_tensor(loc, device=Y.device)
        Xf = Rs[tl].reshape(-1, Rc.shape[2])
        mu, sd = Xf.mean(dim=0), Xf.std(dim=0).clamp_min(1e-12)
        B = torch.linalg.lstsq(
            _design(Xf, mu, sd), Ys[tl].reshape(-1, Y.shape[2])
        ).solution
        proj = (
            _design(Rs.reshape(-1, Rc.shape[2]), mu, sd)[:, 1:] @ B[1:]
        )  # kinematic part only
        if stratum is None:
            proj = proj + B[:1]
        res = Y[tr].reshape(-1, Y.shape[2]).double() - proj
        out[tr] = res.to(Y.dtype).reshape(len(rows), Y.shape[1], -1)
    return out
