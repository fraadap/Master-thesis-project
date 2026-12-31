"""Decoding of the continuous rating with and without the movement of the cursor (thesis table of the hand).

The EEG features are the log band powers of five bands (theta 4-7, alpha 8-13, low beta 14-21, high beta 22-29,
gamma 30-45 Hz; Welch with windows of 2 s and 50% overlap, natural logarithm of the integral of the PSD) on the 27
channels without FP1, FPz, FP2, F7 and F8, computed on the signal of the final pipeline (common average of 33
channels, cleaned with its ICA) over the interval of every segment; FCz is not used. The kinematics are the 12 signed
quantities of :mod:`crossstim.bcmi.cursor` on the interval of the rating aligned to the delay of the report, per axis.

The engine is the same nested ridge regression for every model: outer and inner folds grouped by piece with the
companion segment purged, targets centered within run with the means of the training rows, a penalty per target from
the inner cross-validation, ten seeds of the folds, every participant separately:

- ``A0``: EEG -> rating;
- ``A1``: two stages, kinematics -> rating with its own penalty, then EEG -> residuals; the gain of the EEG is the
  increase of the within-run R2 (``M1``: all 12 quantities; ``M1b``: only the 6 unsigned ones);
- ``A3``: EEG residualized on the kinematics within every split, then ridge on the rating;
- ``A5``: the kinematics alone (the first stage of ``A1``).

The gain of the EEG beyond the kinematics is tested with a one-sided Wilcoxon test over participants and the Holm
correction over the two axes. The power check (``S3``) injects the rating into permuted EEG and repeats the test.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import welch
from sklearn.model_selection import GroupKFold

from crossstim.bcmi import cursor as kin
from crossstim.bcmi.cursor import zscore_by_run
from crossstim.bcmi.data.groups import companion_purger, purged_group_folds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RTOL = 1e-10
TARGETS = ("valence", "arousal")
SEEDS = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]
ALPHAS = np.logspace(-1, 5, 13)
ALPHAS_FIRST_STAGE = np.logspace(-3, 5, 17)
S3_SEED = 17017 + 5
BANDS_C = {"theta": [4, 7], "alpha": [8, 13], "low_beta": [14, 21], "high_beta": [22, 29], "gamma": [30, 45]}
DROP_C = ["FP1", "FPz", "FP2", "F7", "F8"]

Plan = list[tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]]


def band_logpower(
    data: np.ndarray,
    sfreq: float,
    segments: list[tuple[int, int]],
    bands: dict[str, list[float]],
    window_s: float,
    overlap: float,
) -> np.ndarray:
    """Natural logarithm of the band power (integral of the Welch PSD): ``(n_seg, n_ch, n_bands)``."""
    nper = int(round(window_s * sfreq))
    out = np.empty((len(segments), data.shape[0], len(bands)))
    for k, (s, n) in enumerate(segments):
        f, P = welch(
            data[:, s : s + n],
            fs=sfreq,
            nperseg=nper,
            noverlap=int(nper * overlap),
            axis=-1,
        )
        df = f[1] - f[0]
        for b, (lo, hi) in enumerate(bands.values()):
            m = (f >= lo) & (f <= hi)
            out[k, :, b] = np.log(P[:, m].sum(axis=1) * df)
    return out


def grouped_folds(
    groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped folds (``GroupKFold`` with shuffling)."""
    groups = np.asarray(groups)
    k = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(gkf.split(np.zeros(len(groups)), groups=groups))


def run_means(
    Y: np.ndarray, runs: np.ndarray, fit_idx: np.ndarray, apply_idx: np.ndarray
) -> np.ndarray:
    """Mean per run of ``Y`` computed on ``fit_idx`` and returned for the rows ``apply_idx``.

    Runs absent from ``fit_idx`` take the global mean of ``Y[fit_idx]``.
    """
    Yf, rf = Y[fit_idx], runs[fit_idx]
    out = np.tile(Yf.mean(axis=0), (len(apply_idx), 1))
    ra = runs[apply_idx]
    for r in np.unique(ra):
        m = rf == r
        if m.any():
            out[ra == r] = Yf[m].mean(axis=0)
    return out


def center_by_run(A: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """Columns centered within run."""
    A = np.asarray(A, float)
    out = A.copy()
    for r in np.unique(runs):
        m = runs == r
        out[m] = A[m] - A[m].mean(axis=0)
    return out


def subject_seed(seed: int, subject: str) -> int:
    """Seed of a participant: ``seed + 101 * (number - 1)``.

    It does not change when a participant is removed from the set.
    """
    m = re.search(r"(\d+)$", subject)
    if m is None:
        raise ValueError(f"subject id without number: {subject!r}")
    return int(seed) + 101 * (int(m.group(1)) - 1)


def fold_plan(groups: np.ndarray, keys: np.ndarray, n_outer: int, n_inner: int, seed: int) -> Plan:
    """Outer folds grouped by piece with the companion segment purged, and the inner folds of every outer fold."""
    groups = np.asarray(groups)
    folds, purge = purged_group_folds(groups, keys, n_outer, seed), companion_purger(keys)
    plan = []
    for f, (tr, te) in enumerate(folds):
        inner = []
        for a_rel, b_rel in grouped_folds(groups[tr], n_inner, seed + 1000 + f):
            ia, ib = tr[a_rel], tr[b_rel]
            if purge is not None:
                ia = purge(ia, ib)
            inner.append((ia, ib))
        plan.append((tr, te, inner))
    return plan


def parts(Xa: torch.Tensor, Xb: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Decomposition of the training rows for ridge regression on a batch of splits.

    ``Xa`` ``(B, na, p)``, ``Xb`` ``(B, nb, p)``, centered on the mean of ``Xa``. Returns ``(s, keep, U, XbV)``:
    singular values, mask, left singular vectors and the projection of ``Xb``.
    """
    mu = Xa.mean(dim=1, keepdim=True)
    Xa, Xb = Xa - mu, Xb - mu
    n, p = Xa.shape[1], Xa.shape[2]
    if p > n:
        w, U = torch.linalg.eigh(Xa @ Xa.transpose(1, 2))
        keep = w > RTOL * w.amax(dim=1, keepdim=True)
        s = torch.where(keep, torch.sqrt(w.clamp_min(0)), torch.ones_like(w))
        Vt = (U.transpose(1, 2) @ Xa) / s[..., None]
        XbV = Xb @ Vt.transpose(1, 2)
    else:
        w, V = torch.linalg.eigh(Xa.transpose(1, 2) @ Xa)
        keep = w > RTOL * w.amax(dim=1, keepdim=True)
        s = torch.where(keep, torch.sqrt(w.clamp_min(0)), torch.ones_like(w))
        U = (Xa @ V) / s[:, None, :]
        XbV = Xb @ V
    return s, keep, U, XbV


def _expand(pt: tuple[torch.Tensor, ...], b: int) -> tuple[torch.Tensor, ...]:
    return tuple(t.expand(b, *t.shape[1:]) for t in pt)


def errors(pt: tuple[torch.Tensor, ...], Ya: torch.Tensor, Yb: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """Squared error on ``b`` for every penalty: ``(B, A, m)``; ``Ya`` ``(B, na, m)``."""
    s, keep, U, XbV = pt
    UtY = U.transpose(1, 2) @ Ya
    shrink = keep[:, None, :] * s[:, None, :] / (s[:, None, :] ** 2 + alphas[None, :, None])  # (B, A, r)
    W = shrink[..., None] * UtY[:, None]  # (B, A, r, m): never materialise (B, A, nb, r)
    pred = XbV[:, None] @ W  # (B, A, nb, m)
    return ((Yb[:, None] - pred) ** 2).sum(dim=2)


def predict(pt: tuple[torch.Tensor, ...], Ya: torch.Tensor, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Predictions on ``b`` and fitted values on ``a`` with one penalty per (batch, target) ``(B, m)``."""
    s, keep, U, XbV = pt
    UtY = U.transpose(1, 2) @ Ya
    s2 = s[:, :, None] ** 2
    shrink = keep[:, :, None] * s[:, :, None] / (s2 + alpha[:, None, :])
    fitted = U @ (keep[:, :, None] * s2 / (s2 + alpha[:, None, :]) * UtY)
    return XbV @ (shrink * UtY), fitted


def residualise_split(Xa: torch.Tensor, Xb: torch.Tensor, Ka: torch.Tensor, Kb: torch.Tensor,
                      ca: np.ndarray | None = None, cb: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Residuals of ``Xa`` and ``Xb`` on ``K`` (``(B, n, k)``) with OLS and an intercept fitted on ``a``.

    With ``ca``/``cb`` (course codes): ``X`` and ``K`` are centered on the mean course of ``a`` per code, the
    coefficients are fitted on the deviations and only ``(K - course) B`` is subtracted.
    """
    if ca is not None:
        cX = {c: Xa[:, torch.as_tensor(np.flatnonzero(ca == c), device=Xa.device)].mean(dim=1, keepdim=True) for c in np.unique(ca)}
        cK = {c: Ka[:, torch.as_tensor(np.flatnonzero(ca == c), device=Ka.device)].mean(dim=1, keepdim=True) for c in np.unique(ca)}
        allK = Ka.mean(dim=1, keepdim=True)

        def dev(A: torch.Tensor, codes: np.ndarray, cent: dict, default: torch.Tensor) -> torch.Tensor:
            out = A.clone()
            for c in np.unique(codes):
                i = torch.as_tensor(np.flatnonzero(codes == c), device=A.device)
                out[:, i] = A[:, i] - cent.get(c, default)
            return out

        Xd = dev(Xa.expand(Ka.shape[0], *Xa.shape[1:]), ca, cX, Xa.mean(dim=1, keepdim=True))
        Kad, Kbd = dev(Ka, ca, cK, allK), dev(Kb, cb, cK, allK)
        one = torch.ones((*Kad.shape[:2], 1), dtype=Ka.dtype, device=Ka.device)
        coef = torch.linalg.pinv(torch.cat([one, Kad], dim=2)) @ Xd
        return Xa - Kad @ coef[:, 1:], Xb - Kbd @ coef[:, 1:]
    one_a = torch.ones((*Ka.shape[:2], 1), dtype=Ka.dtype, device=Ka.device)
    one_b = torch.ones((*Kb.shape[:2], 1), dtype=Kb.dtype, device=Kb.device)
    Za, Zb = torch.cat([one_a, Ka], dim=2), torch.cat([one_b, Kb], dim=2)
    coef = torch.linalg.pinv(Za) @ Xa
    return Xa - Za @ coef, Xb - Zb @ coef


class Decoder:
    """One participant and one seed (fixed folds). ``X`` ``(n, p)``, ``Y`` ``(n, m)``."""

    def __init__(self, X, Y: np.ndarray, runs: np.ndarray, plan: Plan, dtype: torch.dtype = torch.float64):
        self.X = torch.as_tensor(np.asarray(X) if not torch.is_tensor(X) else X, dtype=dtype, device=DEVICE)
        self.Y = np.asarray(Y, float)
        self.Y = self.Y[:, None] if self.Y.ndim == 1 else self.Y
        self.runs, self.plan, self.dtype = np.asarray(runs), plan, dtype
        self._cache = None

    def _t(self, a) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a, float), dtype=self.dtype, device=DEVICE)

    def _idx(self, i: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(i, device=DEVICE)

    def _centred(self, Y: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (self._t(Y[ia] - run_means(Y, self.runs, ia, ia))[None],
                self._t(Y[ib] - run_means(Y, self.runs, ia, ib))[None])

    def x_parts(self) -> list:
        """Decompositions of ``X`` for every split (computed once)."""
        if self._cache is None:
            X = self.X[None]
            self._cache = [([parts(X[:, self._idx(ia)], X[:, self._idx(ib)]) for ia, ib in inner],
                            parts(X[:, self._idx(tr)], X[:, self._idx(te)])) for tr, te, inner in self.plan]
        return self._cache

    def ridge(self, alphas: np.ndarray, Y: np.ndarray | None = None) -> dict:
        """A0: ``ridge`` (predicted deviation within run), ``base``, ``alpha`` ``(n_fold, m)``."""
        Y = self.Y if Y is None else (Y[:, None] if Y.ndim == 1 else Y)
        n, m = Y.shape
        al = self._t(alphas)
        pred, base, chosen = np.zeros((n, m)), np.zeros((n, m)), []
        for (tr, te, inner), (ip, op) in zip(self.plan, self.x_parts(), strict=True):
            err = torch.zeros((1, len(alphas), m), dtype=self.dtype, device=DEVICE)
            for (ia, ib), pt in zip(inner, ip, strict=True):
                Ya, Yb = self._centred(Y, ia, ib)
                err += errors(pt, Ya, Yb, al)
            a = al[err.argmin(dim=1)]  # (1, m)
            Ytr, _ = self._centred(Y, tr, te)
            pred[te] = predict(op, Ytr, a)[0][0].cpu().numpy()
            base[te] = run_means(Y, self.runs, tr, te)
            chosen.append(a[0].cpu().numpy())
        return {"ridge": pred, "base": base, "alpha": np.vstack(chosen)}

    def two_stage(self, K: np.ndarray, alphas_c: np.ndarray, alphas_m: np.ndarray, Y: np.ndarray | None = None) -> dict:
        """A1: ``K`` ``(B, n, k)``. Returns ``conf``, ``main`` ``(B, n, m)``, ``base`` and the penalties."""
        Y = self.Y if Y is None else (Y[:, None] if Y.ndim == 1 else Y)
        Kt = self._t(K)
        b, (n, m) = Kt.shape[0], Y.shape
        ac, am = self._t(alphas_c), self._t(alphas_m)
        conf, main = torch.zeros((b, n, m), dtype=self.dtype), torch.zeros((b, n, m), dtype=self.dtype)
        base, ach, amh = np.zeros((n, m)), [], []
        for (tr, te, inner), (ip, op) in zip(self.plan, self.x_parts(), strict=True):
            err_c = torch.zeros((b, len(alphas_c), m), dtype=self.dtype, device=DEVICE)
            st1 = []
            for ia, ib in inner:
                Ra, Rb = self._centred(Y, ia, ib)
                pk = parts(Kt[:, self._idx(ia)], Kt[:, self._idx(ib)])
                err_c += errors(pk, Ra.expand(b, -1, -1), Rb.expand(b, -1, -1), ac)
                st1.append((Ra, Rb, pk))
            a_c = ac[err_c.argmin(dim=1)]  # (b, m)
            err_m = torch.zeros((b, len(alphas_m), m), dtype=self.dtype, device=DEVICE)
            for (Ra, Rb, pk), px in zip(st1, ip, strict=True):
                pb, fa = predict(pk, Ra.expand(b, -1, -1), a_c)
                err_m += errors(_expand(px, b), Ra - fa, Rb - pb, am)
            a_m = am[err_m.argmin(dim=1)]
            Rtr, _ = self._centred(Y, tr, te)
            pk = parts(Kt[:, self._idx(tr)], Kt[:, self._idx(te)])
            cte, ftr = predict(pk, Rtr.expand(b, -1, -1), a_c)
            mte, _ = predict(_expand(op, b), Rtr - ftr, a_m)
            ti = torch.as_tensor(te)
            conf[:, ti], main[:, ti] = cte.cpu(), mte.cpu()
            base[te] = run_means(Y, self.runs, tr, te)
            ach.append(a_c.cpu().numpy())
            amh.append(a_m.cpu().numpy())
        return {"conf": conf.numpy(), "main": main.numpy(), "total": (conf + main).numpy(), "base": base,
                "alpha_c": np.stack(ach, axis=1), "alpha_m": np.stack(amh, axis=1)}

    def residualised(self, K: np.ndarray, alphas: np.ndarray, Y: np.ndarray | None = None, chunk: int | None = None,
                     course: np.ndarray | None = None) -> dict:
        """A3: ``X`` residualized on ``K`` ``(B, n, k)`` within every split, then ridge on ``Y``.

        ``course`` (optional): course codes for the residualization within the fold.
        """
        Y = self.Y if Y is None else (Y[:, None] if Y.ndim == 1 else Y)
        K = np.asarray(K, float)
        b_all, (n, m) = K.shape[0], Y.shape
        if chunk is None:
            per = self.X.shape[0] * self.X.shape[1] * self.X.element_size() * 4
            chunk = max(1, min(b_all, int(2e9 // max(per, 1))))
        al = self._t(alphas)
        pred, base, chosen = np.zeros((b_all, n, m)), np.zeros((n, m)), np.zeros((b_all, len(self.plan), m))
        X = self.X[None]
        for c0 in range(0, b_all, chunk):
            Kt = self._t(K[c0 : c0 + chunk])
            b = Kt.shape[0]
            for f, (tr, te, inner) in enumerate(self.plan):
                err = torch.zeros((b, len(alphas), m), dtype=self.dtype, device=DEVICE)
                for ia, ib in inner:
                    ta, tb = self._idx(ia), self._idx(ib)
                    Xa, Xb = residualise_split(X[:, ta], X[:, tb], Kt[:, ta], Kt[:, tb],
                                               None if course is None else course[ia], None if course is None else course[ib])
                    Ya, Yb = self._centred(Y, ia, ib)
                    err += errors(parts(Xa.expand(b, -1, -1), Xb.expand(b, -1, -1)), Ya.expand(b, -1, -1), Yb.expand(b, -1, -1), al)
                a = al[err.argmin(dim=1)]
                ta, tb = self._idx(tr), self._idx(te)
                Xa, Xb = residualise_split(X[:, ta], X[:, tb], Kt[:, ta], Kt[:, tb],
                                           None if course is None else course[tr], None if course is None else course[te])
                Ytr, _ = self._centred(Y, tr, te)
                p, _ = predict(parts(Xa.expand(b, -1, -1), Xb.expand(b, -1, -1)), Ytr.expand(b, -1, -1), a)
                pred[c0 : c0 + b][:, te] = p.cpu().numpy()
                chosen[c0 : c0 + b, f] = a.cpu().numpy()
                base[te] = run_means(Y, self.runs, tr, te)
            del Kt
        return {"ridge": pred, "base": base, "alpha": chosen}


def r_within(pred: np.ndarray, Y: np.ndarray, runs: np.ndarray, flat_rtol: float = 1e-20) -> np.ndarray:
    """Within-run correlation per column; a predictor without variance within run (constant) gives 0.

    "Constant" is relative to the scale of the predictor (within-run variance at most ``flat_rtol`` times its sum of
    squares), so the tiny predictions of a strongly penalized ridge remain ordinary correlations.
    """
    pred, Y = np.asarray(pred, float), np.asarray(Y, float)
    pred, Y = (pred[:, None] if pred.ndim == 1 else pred), (Y[:, None] if Y.ndim == 1 else Y)
    pc, yc = center_by_run(pred, runs), center_by_run(Y, runs)
    sp = (pc**2).sum(axis=0)
    sy = (yc**2).sum(axis=0)
    flat = sp <= flat_rtol * (pred**2).sum(axis=0)
    den = np.sqrt(np.where(flat, 1.0, sp) * np.where(sy > 0, sy, 1.0))
    return np.where(flat | (sy <= 0), 0.0, (pc * yc).sum(axis=0) / den)


def r2_within(pred: np.ndarray, Y: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """Within-run R2 (predictions and targets centered within run); a null predictor gives 0."""
    pc, yc = center_by_run(pred, runs), center_by_run(Y, runs)
    ss = (yc**2).sum(axis=0)
    return np.where(ss > 0, 1 - ((yc - pc) ** 2).sum(axis=0) / np.where(ss > 0, ss, 1), np.nan)


def two_stage_metrics(ts: dict, Y: np.ndarray, runs: np.ndarray, i: int = 0) -> dict[str, np.ndarray]:
    """For batch ``i``: dR2 = R2w(total) - R2w(first stage), r_A1 = within-run r between the EEG stage and the
    residual of the first stage, r and R2 of the first stage (A5).
    """
    Y = Y[:, None] if Y.ndim == 1 else Y
    conf, main, total = ts["conf"][i], ts["main"][i], ts["total"][i]
    r2c, r2t = r2_within(conf, Y, runs), r2_within(total, Y, runs)
    return {"delta_r2": r2t - r2c, "r_a1": r_within(main, Y - conf, runs), "r_conf": r_within(conf, Y, runs),
            "r2_conf": r2c, "r_total": r_within(total, Y, runs)}


def kin_stacks(kraw: np.ndarray, runs: np.ndarray) -> dict[str, list[np.ndarray]]:
    """Per axis: full (12) and unsigned (6, zero-padded to 12) regressors, transformed (log1p, z within run)."""
    F = kin.SEGMENT_FEATURES
    out = {"full": [], "unsigned": []}
    for ax in range(2):
        Kk = kin.transform_segment(kraw[:, ax, :], runs)
        u = np.zeros_like(Kk)
        u[:, : len(kin.UNSIGNED_FEATURES)] = Kk[:, [F.index(c) for c in kin.UNSIGNED_FEATURES]]
        out["full"].append(Kk)
        out["unsigned"].append(u)
    return out


def _inject(X, Y, runs, gain, rng):
    """Rows permuted within run plus ``gain`` times the target standardized within run, along a random direction."""
    perm = np.arange(len(X))
    for r in np.unique(runs):
        i = np.flatnonzero(runs == r)
        perm[i] = rng.permutation(i)
    X = X[perm].copy()
    for j in range(Y.shape[1]):
        w = rng.normal(size=X.shape[1])
        X += gain * np.outer(zscore_by_run(Y[:, j : j + 1], runs)[:, 0], w / np.linalg.norm(w))
    return X


def fit_subject(X, Y, runs, K, groups, keys, sub, seed, alphas, alphas_c, a3: bool = True) -> list[dict]:
    """One participant and fold seed: A0, A1 (dR2, r_A1), M1b, A5 and A3 with the kinematics of each axis."""
    plan = fold_plan(groups, keys, 5, 4, subject_seed(seed, sub))
    dec = Decoder(X, Y, runs, plan, torch.float64)
    a0 = dec.ridge(alphas)["ridge"]
    r0, r20 = r_within(a0, Y, runs), r2_within(a0, Y, runs)
    ts = dec.two_stage(np.stack([K["full"][0], K["unsigned"][0], K["full"][1], K["unsigned"][1]]), alphas_c, alphas)
    out = []
    for j, t in enumerate(TARGETS):
        i_full, i_uns = (0, 1) if j == 0 else (2, 3)
        m1, mb = two_stage_metrics(ts, Y, runs, i_full), two_stage_metrics(ts, Y, runs, i_uns)
        rec = {"subject": sub, "seed": seed, "target": t, "A0_r": float(r0[j]), "A0_r2": float(r20[j]),
               "A1_dR2": float(m1["delta_r2"][j]), "A1_r_a1": float(m1["r_a1"][j]), "M1b_dR2": float(mb["delta_r2"][j]),
               "A5_r": float(m1["r_conf"][j]), "A5_r2": float(m1["r2_conf"][j]), "n_rows": len(Y)}
        out.append(rec)
    if a3:
        for j in range(2):
            a3p = dec.residualised(K["full"][j][None], alphas)["ridge"][0]
            out[j]["A3_r"] = float(r_within(a3p, Y, runs)[j])
            out[j]["A3_r2"] = float(r2_within(a3p, Y, runs)[j])
    del dec
    return out


def family(vals: dict[str, np.ndarray]) -> dict:
    """One-sided Wilcoxon tests over participants with Holm correction over the two axes."""
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    p = {t: (float(stats.wilcoxon(v, alternative="greater").pvalue) if np.any(v != 0) else 1.0) for t, v in vals.items()}
    ph = multipletests([p[t] for t in TARGETS], method="holm")[1]
    return {t: {"median": float(np.median(vals[t])), "n_positive": int((vals[t] > 0).sum()), "n": int(len(vals[t])),
                "p": p[t], "p_holm": float(ph[i]), "significant": bool(ph[i] < 0.05)} for i, t in enumerate(TARGETS)}


def summarise(per: pd.DataFrame) -> dict:
    """Medians over participants (after averaging the seeds) and the tests of ``M1`` and ``M1b``."""
    s = per.groupby(["target", "subject"]).mean(numeric_only=True)
    res = {"n_subjects": int(per.subject.nunique()), "n_segments": int(per.drop_duplicates(["subject"]).n_rows.sum())}
    for c in ("A0_r", "A0_r2", "A5_r", "A5_r2", "A3_r", "A1_r_a1"):
        if c in s:
            res[c] = {t: float(s.loc[t][c].median()) for t in TARGETS}
    res["M1"] = family({t: s.loc[t]["A1_dR2"].to_numpy() for t in TARGETS})
    res["M1b"] = family({t: s.loc[t]["M1b_dR2"].to_numpy() for t in TARGETS})
    return res


def s3_power(f: Path) -> dict:
    """Detection rate of ``M1`` and ``M1b`` over the realizations of the power check."""
    d = pd.read_csv(f)
    out = {"M1": {t: [] for t in TARGETS}, "M1b": {t: [] for t in TARGETS}}
    r0 = {t: [] for t in TARGETS}
    for _, g in d.groupby("realisation"):
        s = g.groupby(["target", "subject"]).mean(numeric_only=True)
        for name, col in (("M1", "A1_dR2"), ("M1b", "M1b_dR2")):
            fam = family({t: s.loc[t][col].to_numpy() for t in TARGETS})
            for t in TARGETS:
                out[name][t].append(fam[t]["p_holm"] < 0.05)
        for t in TARGETS:
            r0[t].append(float(s.loc[t].A0_r.median()))
    res = {k: {t: float(np.mean(v[t])) for t in TARGETS} for k, v in out.items()}
    res["n_detected"] = {k: {t: int(np.sum(v[t])) for t in TARGETS} for k, v in out.items()}
    res["n_realisations"] = int(d.realisation.nunique())
    res["median_r_A0"] = {t: float(np.median(r0[t])) for t in TARGETS}
    return res


def hand_features(run: str, labels: pd.DataFrame) -> dict:
    """EEG features of every segment of a run and the kinematics on the interval of the rating of every label row.

    The EEG is the 1-45 Hz branch of the final pipeline (33 channels, common average), cleaned with the saved ICA and
    the chosen rule; the band powers are computed over the interval of the segment on the 32 recorded channels.
    """
    import json

    import mne

    from crossstim.bcmi import paths
    from crossstim.bcmi.data.cache import load_segments, raw100_dir
    from crossstim.bcmi.preprocessing import FS, backprojection, car_with_fcz, load_run, remove_components

    phase = run.split("_")[0]
    segs = load_segments(run)
    raw, meta, fs_native = load_run(run)
    raw33 = car_with_fcz(raw)
    chs = list(raw33.ch_names)
    X45 = raw33.copy().filter(1.0, 45.0, verbose="error").get_data()
    ica = mne.preprocessing.read_ica(paths.derived("preproc", "ica", f"{run}-ica.fif"), verbose="error")
    lab = json.loads(paths.derived("preproc", "ica", f"{run}-iclabel.json").read_text(encoding="utf-8"))
    S, W = backprojection(ica, X45)
    Xc = remove_components(X45, S, W, [int(k) for k in lab["excluded"]["R1"]])
    ratio = FS / fs_native
    seg250 = [(int(round(s["start"] * ratio)), int(round(s["n"] * ratio))) for s in segs]
    ch32 = list(meta["eeg_channels"])
    lnp = band_logpower(Xc[[chs.index(c) for c in ch32]], FS, seg250, BANDS_C, 2.0, 0.5)
    fs, x, y = kin.cursor(raw100_dir(), phase, run)
    series, moving, _ = kin.run_kinematics(x, y, fs)
    kin_rows = []
    for r in labels.itertuples():
        rec = []
        for ax in ("valence", "arousal"):
            a = int(r.start) + int(round(getattr(r, f"d_{ax}") * fs))
            n = int(round(getattr(r, f"end_{ax}") * fs))
            f = kin.segment_features(x, y, fs, series, moving, a, n)
            rec.append([f[k] for k in kin.SEGMENT_FEATURES])
        kin_rows.append(rec)
    return {"eeg_keys": [f"{phase}|{s['segment_id']}" for s in segs], "lnp": lnp, "channels": ch32,
            "kin_keys": labels.row_key.tolist(),
            "kin": np.asarray(kin_rows, float).reshape(len(labels), 2, len(kin.SEGMENT_FEATURES))}


def design(lab: pd.DataFrame, feats: dict) -> dict:
    """Rows, EEG features (z within run), targets (rating aligned to the delay), kinematics, groups and trial keys."""
    m = (lab.ft_usable & np.isfinite(lab.M_a_valence) & np.isfinite(lab.M_a_arousal)).to_numpy()
    d = lab[m].reset_index(drop=True)
    epos = {k: i for i, k in enumerate(feats["eeg_key"])}
    kpos = {k: i for i, k in enumerate(feats["kin_key"])}
    lnp = feats["lnp"][[epos[k] for k in d.row_key]]
    chs = list(feats["channels"])
    ci = [i for i, c in enumerate(chs) if c not in DROP_C]
    X = zscore_by_run(lnp[:, ci, :].reshape(len(d), -1), d.run_id.to_numpy())
    return {"d": d, "X": X, "Y": d[["M_a_valence", "M_a_arousal"]].to_numpy(float),
            "kin": feats["kin"][[kpos[k] for k in d.row_key]], "groups": d.group_audio.to_numpy(),
            "keys": d.trial_key.to_numpy()}


def run_segment(D: dict) -> tuple[pd.DataFrame, dict]:
    """All participants and fold seeds; returns the per-participant table and the summary."""
    rows = []
    subs = D["d"].subject.to_numpy()
    for sub in sorted(np.unique(subs)):
        m = subs == sub
        runs = D["d"].run_id.to_numpy()[m]
        X = zscore_by_run(D["X"][m], runs)
        K = kin_stacks(D["kin"][m], runs)
        for b in SEEDS:
            rows += fit_subject(X, D["Y"][m], runs, K, D["groups"][m], D["keys"][m], sub, b, ALPHAS, ALPHAS_FIRST_STAGE)
    per = pd.DataFrame(rows)
    return per, summarise(per)


def run_s3(D: dict, gain: float, realisations: range, all_seeds: bool = False) -> pd.DataFrame:
    """Power check: the rating injected with ``gain`` into EEG rows permuted within run, ``M1`` and ``M1b`` only."""
    gi = int(round(gain * 100))
    subs = sorted(np.unique(D["d"].subject))
    rec = []
    for i in realisations:
        seeds = SEEDS if all_seeds else [SEEDS[i % len(SEEDS)]]
        for si, sub in enumerate(subs):
            m = (D["d"].subject == sub).to_numpy()
            runs = D["d"].run_id.to_numpy()[m]
            rng = np.random.default_rng([S3_SEED, gi, i, si, 0])
            Y = D["Y"][m]
            X = _inject(zscore_by_run(D["X"][m], runs), Y, runs, gain, rng)
            K = kin_stacks(D["kin"][m], runs)
            for b in seeds:
                for r in fit_subject(X, Y, runs, K, D["groups"][m], D["keys"][m], sub, b, ALPHAS, ALPHAS_FIRST_STAGE, a3=False):
                    rec.append({"realisation": i, **r})
    return pd.DataFrame(rec)
