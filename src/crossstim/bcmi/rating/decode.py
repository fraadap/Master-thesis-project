"""Nested two-stage ridge regression of the rating, with separate penalties for the two stages.

Folds are grouped by piece within each participant (same listener) or by participant (new listener, leave one
subject out); the features are standardized within the fold, and intervals come from a bootstrap over pieces.

Stage 1 is the reference (constant, music, music plus controls) and stage 2 the EEG fitted on the residuals of
stage 1; in the inner cross-validation stage 1 is refitted on every split. The parts that do not depend on the EEG
are computed once (:func:`stage1_cache`), so the battery of injected signals only repeats stage 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ALPHAS = np.logspace(-2, 5, 15)


def ridge_path(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray
) -> np.ndarray:
    """Predictions ``(n_te, n_alpha)`` of ridge regression with X standardized and y centered on the training rows."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ (ytr - ym)
    D = s[:, None] / (s[:, None] ** 2 + alphas[None, :])  # (k, n_alpha)
    coef = Vt.T @ (D * Uy[:, None])  # (p, n_alpha)
    return B @ coef + ym


@dataclass
class Folds:
    outer: list[tuple[np.ndarray, np.ndarray]]
    inner: list[
        list[tuple[np.ndarray, np.ndarray]]
    ]  # indices into the outer training rows


def purge(train: np.ndarray, test: np.ndarray, trial: np.ndarray) -> np.ndarray:
    """Training rows without the rows of the trials that have rows in the test fold."""
    bad = np.isin(trial[train], np.unique(trial[test]))
    return train[~bad]


def group_folds(
    idx: np.ndarray,
    groups: np.ndarray,
    strata: np.ndarray,
    trial: np.ndarray,
    k: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds of ``idx`` grouped by piece, stratified, purged of the companion segment."""
    g = groups[idx]
    kk = min(k, len(np.unique(g)))
    if kk < 2:
        return []
    _, cnt = np.unique(strata[idx], return_counts=True)
    if (
        cnt.max() < kk
    ):  # too few members per stratum (small subsets): unstratified grouped folds
        from sklearn.model_selection import GroupKFold

        split = GroupKFold(n_splits=kk, shuffle=True, random_state=seed).split(
            np.zeros(len(idx)), groups=g
        )
    else:
        split = StratifiedGroupKFold(
            n_splits=kk, shuffle=True, random_state=seed
        ).split(np.zeros(len(idx)), strata[idx], g)
    out = []
    for tr, te in split:
        a, b = idx[tr], idx[te]
        out.append((purge(a, b, trial), b))
    return out


def within_folds(subject: np.ndarray, groups: np.ndarray, strata: np.ndarray, trial: np.ndarray, rows: np.ndarray, seed: int,
                 k_out: int = 5, k_in: int = 5) -> dict[str, Folds]:
    """Per participant: 5 outer folds by piece, 5 inner folds by piece on the outer training set."""
    out = {}
    for s in np.unique(subject[rows]):
        idx = rows[subject[rows] == s]
        if (
            len(np.unique(groups[idx])) < 4
        ):  # too few audio for a within-subject CV: subject skipped
            continue
        outer = group_folds(idx, groups, strata, trial, k_out, seed)
        inner = [
            group_folds(tr, groups, strata, trial, k_in, seed + 1 + f)
            for f, (tr, _) in enumerate(outer)
        ]
        out[s] = Folds(outer, inner)
    return out


def loso_folds(
    subject: np.ndarray, rows: np.ndarray, k_in: int = 5, seed: int = 0
) -> dict[str, Folds]:
    """Leave one subject out; inner folds by subject on the training subjects."""
    out = {}
    subs = np.unique(subject[rows])
    for s in subs:
        te = rows[subject[rows] == s]
        tr = rows[subject[rows] != s]
        others = np.unique(subject[tr])
        rng = np.random.default_rng(seed)
        perm = rng.permutation(others)
        parts = np.array_split(perm, min(k_in, len(others)))
        inner = [
            (tr[~np.isin(subject[tr], p)], tr[np.isin(subject[tr], p)]) for p in parts
        ]
        out[s] = Folds([(tr, te)], [inner])
    return out


def _best_alpha(X: np.ndarray, y: np.ndarray, inner: list, alphas: np.ndarray) -> float:
    err = np.zeros(len(alphas))
    for a, b in inner:
        p = ridge_path(X[a], y[a], X[b], alphas)
        err += ((p - y[b][:, None]) ** 2).sum(0)
    return float(alphas[int(np.argmin(err))])


def _pred(
    X: np.ndarray | None, y: np.ndarray, tr: np.ndarray, te: np.ndarray, alpha: float
) -> np.ndarray:
    """One stage with a fixed penalty; ``X`` None means the constant (mean of the training rows)."""
    if X is None:
        return np.full(len(te), y[tr].mean())
    return ridge_path(X[tr], y[tr], X[te], np.array([alpha]))[:, 0]


def stage1_cache(
    X1: np.ndarray | None,
    y: np.ndarray,
    folds: dict[str, Folds],
    alphas: np.ndarray = ALPHAS,
) -> dict:
    """Stage 1 for every outer fold.

    The penalty is chosen in the inner cross-validation (by piece or by subject); the predictions are kept on the outer
    training rows (in sample, for the residuals) and on the test rows; for every inner split stage 1 is refitted on the
    inner training rows with the same penalty (in sample and on the validation rows), giving the residuals on which
    stage 2 chooses its penalty.
    """
    cache = {}
    for s, F in folds.items():
        for f, ((tr, te), inner) in enumerate(zip(F.outer, F.inner, strict=True)):
            al = _best_alpha(X1, y, inner, alphas) if X1 is not None else 0.0
            inn = [(_pred(X1, y, a, a, al), _pred(X1, y, a, b, al)) for a, b in inner]
            cache[(s, f)] = (_pred(X1, y, tr, tr, al), _pred(X1, y, tr, te, al), inn)
    return cache


def two_stage(
    X2: np.ndarray,
    y: np.ndarray,
    folds: dict[str, Folds],
    cache: dict,
    alphas: np.ndarray = ALPHAS,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions (stage 1 and total) with stage 2 = ``X2`` fitted on the residuals of stage 1."""
    p1 = np.full(len(y), np.nan)
    pt = np.full(len(y), np.nan)
    for s, F in folds.items():
        for f, ((tr, te), inner) in enumerate(zip(F.outer, F.inner, strict=True)):
            o_tr, o_te, inn = cache[(s, f)]
            err = np.zeros(len(alphas))
            for (a, b), (fa, fb) in zip(inner, inn, strict=True):
                p = ridge_path(X2[a], y[a] - fa, X2[b], alphas)
                err += (((y[b] - fb)[:, None] - p) ** 2).sum(0)
            best = alphas[int(np.argmin(err))]
            r = y[tr] - o_tr
            p2 = ridge_path(X2[tr], r, X2[te], np.array([best]))[:, 0]
            p1[te] = o_te
            pt[te] = o_te + p2
    return p1, pt


def stage1_only(cache: dict, folds: dict[str, Folds], n: int) -> np.ndarray:
    """Out-of-fold predictions of stage 1 alone."""
    p = np.full(n, np.nan)
    for s, F in folds.items():
        for f, (_, te) in enumerate(F.outer):
            p[te] = cache[(s, f)][1]
    return p


def audio_bootstrap(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    audio: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[dict, np.ndarray]:
    """Sums of squared errors per model, aggregated per piece and resampled over pieces.

    Returns the observed sums and the matrix of the weights (row 0 = 1).
    """
    aud, inv = np.unique(audio, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = np.vstack(
        [np.ones(len(aud))]
        + [
            np.bincount(rng.integers(0, len(aud), len(aud)), minlength=len(aud))
            for _ in range(n_boot)
        ]
    )
    sse = {
        k: W @ np.bincount(inv, weights=(y - p) ** 2, minlength=len(aud))
        for k, p in preds.items()
    }
    return sse, W


def r2_vs(sse: dict, model: str, ref: str, const: str = "const") -> np.ndarray:
    """(SSE_ref - SSE_model) / SSE_const for every row of weights: R2 of the model minus R2 of the reference."""
    return (sse[ref] - sse[model]) / sse[const]


def ci_p(v: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate (row 0), 95% percentile interval and two-sided p (share of the bootstrap beyond 0, times 2)."""
    b = v[1:]
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return float(v[0]), float(lo), float(hi), float(min(max(p, 1.0 / len(b)), 1.0))


def within_r(y: np.ndarray, p: np.ndarray, subject: np.ndarray) -> float:
    """Correlation between prediction and target after centering both within participant (rows with both defined)."""
    m = np.isfinite(y) & np.isfinite(p)
    yc = y[m] - _gmean(y[m], subject[m])
    pc = p[m] - _gmean(p[m], subject[m])
    den = np.sqrt((yc**2).sum() * (pc**2).sum())
    return float((yc * pc).sum() / den) if den > 0 else 0.0


def _gmean(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    u, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, weights=v)
    n = np.bincount(inv)
    return (s / n)[inv]


def ridge_path_multi(
    Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, alphas: np.ndarray
) -> np.ndarray:
    """As :func:`ridge_path` for several targets (columns of ``Ytr``): ``(n_te, n_alpha, m)`` with a single SVD."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ (Ytr - ym)  # (k, m)
    D = s[:, None] / (s[:, None] ** 2 + alphas[None, :])  # (k, n_alpha)
    BV = B @ Vt.T  # (n_te, k)
    return np.einsum("tk,ka,km->tam", BV, D, Uy) + ym[None, None, :]


def two_stage_multi(
    X2: np.ndarray,
    y: np.ndarray,
    folds: dict[str, Folds],
    caches: list[dict],
    alphas: np.ndarray = ALPHAS,
) -> np.ndarray:
    """:func:`two_stage` for several stages 1 (one per cache) with the same ``X2``: total predictions ``(n, m)``."""
    m = len(caches)
    pt = np.full((len(y), m), np.nan)
    for s, F in folds.items():
        for f, ((tr, te), inner) in enumerate(zip(F.outer, F.inner, strict=True)):
            err = np.zeros((len(alphas), m))
            for j, (a, b) in enumerate(inner):
                Fa = np.column_stack([c[(s, f)][2][j][0] for c in caches])
                Fb = np.column_stack([c[(s, f)][2][j][1] for c in caches])
                p = ridge_path_multi(
                    X2[a], y[a][:, None] - Fa, X2[b], alphas
                )  # (nb, n_alpha, m)
                err += (((y[b][:, None] - Fb)[:, None, :] - p) ** 2).sum(0)
            best = alphas[np.argmin(err, axis=0)]  # (m,)
            O_tr = np.column_stack([c[(s, f)][0] for c in caches])
            O_te = np.column_stack([c[(s, f)][1] for c in caches])
            P = ridge_path_multi(X2[tr], y[tr][:, None] - O_tr, X2[te], np.unique(best))
            ua = list(np.unique(best))
            for k in range(m):
                pt[te, k] = O_te[:, k] + P[:, ua.index(best[k]), k]
    return pt
