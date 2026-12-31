"""Delay of the report: a dynamic model of the cursor, fitted per participant and axis.

On steps of 0.1 s over the first 20 s of every trial,

    y(t + 0.1) = y(t) + k (g(t - d) - y(t)) 0.1 + e,   with g = 4.5 before the delay,

where the goal ``g`` is a linear function of the parameters of the piece (the design of the music model,
standardized, constant within the trial), and the gain ``k`` and the delay ``d`` are specific to the participant.
The delay lies on a grid from 0 to 6 s in steps of 0.5 s and the gain in [0.01, 10]. The model is fitted by
alternating least squares: the goal coefficients given (k, d) by weighted least squares, then (k, d) given the
coefficients in closed form for every delay of the grid. The delay of every participant feeds the labels
(:mod:`crossstim.bcmi.labels`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DT, NSTEP = 0.1, 200
M_GRID = np.arange(0, 61, 5)  # delays 0-6 s every 0.5 s, in steps
K_LO, K_HI = 0.01, 10.0
MAX_IT, TOL = 30, 1e-6


class Dyn:
    """Fit on a set of trials with groups ``grp`` (integers 0..G-1)."""

    def __init__(self, Y: np.ndarray, Xp: np.ndarray, E: np.ndarray | None, grp: np.ndarray) -> None:
        self.A = np.diff(Y, axis=1) / DT  # n x 200 rates
        self.Yc = Y[:, :NSTEP]
        self.Xp, self.E, self.grp = Xp, E, grp
        self.G = int(grp.max()) + 1
        self.n = len(Y)
        self.Saa = np.bincount(grp, weights=(self.A**2).sum(1), minlength=self.G)

    def gpath(self, theta: np.ndarray, phi: np.ndarray | None, m: np.ndarray | None = None) -> np.ndarray:
        """Goal at ``t_j - d`` for every trial (n x 200); ``m`` is the delay in steps of every trial (None: no delay)."""
        base = self.Xp @ theta
        if self.E is None or phi is None:
            g = np.repeat(base[:, None], NSTEP, axis=1)
        else:
            g = base[:, None] + self.E @ phi
        if m is None:
            return g
        out = np.full_like(g, 4.5)
        for mm in np.unique(m):
            r = m == mm
            out[r, mm:] = g[r, : NSTEP - mm] if mm < NSTEP else 4.5
        return out

    def step_theta(self, k: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        kt, mt = k[self.grp], m[self.grp]
        Z = self.A / kt[:, None] + self.Yc  # = g(t - d) on rows j >= m
        w = kt**2
        if self.E is None:
            num = np.zeros(self.n)
            cnt = NSTEP - mt
            for mm in np.unique(mt):
                r = mt == mm
                num[r] = Z[r, mm:].sum(1)
            zbar = num / np.maximum(cnt, 1)
            ww = np.sqrt(w * cnt)
            th = np.linalg.lstsq(self.Xp * ww[:, None], zbar * ww, rcond=None)[0]
            return th, None
        rows_X, rows_E, rows_z, rows_w = [], [], [], []
        for mm in np.unique(mt):
            r = np.flatnonzero(mt == mm)
            L = NSTEP - mm
            rows_X.append(np.repeat(self.Xp[r], L, axis=0))
            rows_E.append(self.E[r, :L, :].reshape(-1, self.E.shape[2]))
            rows_z.append(Z[r, mm:].reshape(-1))
            rows_w.append(np.repeat(w[r], L))
        Xa = np.c_[np.vstack(rows_X), np.vstack(rows_E)]
        sw = np.sqrt(np.concatenate(rows_w))
        b = np.linalg.lstsq(Xa * sw[:, None], np.concatenate(rows_z) * sw, rcond=None)[0]
        p = self.Xp.shape[1]
        return b[:p], b[p:]

    def step_kd(self, theta, phi) -> tuple[np.ndarray, np.ndarray, float]:
        g = self.gpath(theta, phi)
        best_sse = np.full(self.G, np.inf)
        best_k, best_m = np.zeros(self.G), np.zeros(self.G, int)
        for mm in M_GRID:
            Bm = np.full_like(g, 4.5)
            Bm[:, mm:] = g[:, : NSTEP - mm]
            Bm -= self.Yc
            sab = np.bincount(self.grp, weights=(self.A * Bm).sum(1), minlength=self.G)
            sbb = np.bincount(self.grp, weights=(Bm**2).sum(1), minlength=self.G)
            k = np.clip(sab / np.maximum(sbb, 1e-12), K_LO, K_HI)
            sse = self.Saa - 2 * k * sab + k**2 * sbb
            upd = sse < best_sse
            best_sse[upd], best_k[upd], best_m[upd] = sse[upd], k[upd], mm
        return best_k, best_m, float(best_sse.sum())

    def fit(self) -> dict:
        k, m = np.full(self.G, 0.5), np.full(self.G, 10)
        prev = np.inf
        for it in range(MAX_IT):  # noqa: B007 (iteration count reported after the loop)
            theta, phi = self.step_theta(k, m)
            k, m, sse = self.step_kd(theta, phi)
            if abs(prev - sse) / max(sse, 1e-12) < TOL:
                break
            prev = sse
        return {"theta": theta, "phi": phi, "k": k, "m": m, "sse": sse, "it": it + 1}


def standardize(Xr: np.ndarray) -> np.ndarray:
    """Design with an intercept: columns standardized over all rows, constant columns dropped."""
    mu, sd = Xr.mean(0), Xr.std(0)
    keep = sd > 0
    return np.c_[np.ones(len(Xr)), (Xr[:, keep] - mu[keep]) / sd[keep]]


def subject_delays(Y: np.ndarray, X: np.ndarray, subjects: np.ndarray) -> pd.DataFrame:
    """Gain and delay of every participant for one axis.

    ``Y``: trajectories on the 0.1 s grid (n x 201, from 4.5 plus the displacement of the cursor); ``X``: design of
    the music model in raw units (n x p); ``subjects``: participant of every row.
    """
    lv, grp = np.unique(np.asarray(subjects), return_inverse=True)
    fit = Dyn(np.asarray(Y, float), standardize(np.asarray(X, float)), None, grp).fit()
    return pd.DataFrame({"subject": lv, "k": fit["k"], "d_s": fit["m"] * DT})
