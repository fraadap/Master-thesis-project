"""Replication of the personalized decoding of valence and arousal of Daly et al. (2018) on the calibration session.

As close as possible to the original method:

- non-overlapping sub-trials of 1 s in the first 20 s of every trial; a sub-trial is rejected if its maximum
  absolute EEG exceeds 100 uV (after ICA, 1-45 Hz, common average); labels from the mean FEELTRACE of the
  sub-trial in thirds of the 0-9 scale (low < 3, high > 6, neutral excluded), valence and arousal separately;
- features: log of the mean power in 10 bands x 10 regions (Daly et al. 2018, Table 1; POz is absent from this
  montage);
- classifier: kernel ridge regression on +-1 targets, equivalent to an LS-SVM (unpenalized bias), polynomial kernel
  of degree 2 (coef0 = 1, gamma = 1/n_features), features standardized in the fold, penalty per label column chosen
  by inner cross-validation; 10 x 10 cross-validation grouped by trial (one piece per trial in calibration);
- chance: 500 permutations per participant of the label vectors between trials (of the same length when possible),
  with the same pipeline; chance is the mean of the null.

The EEG of this analysis was cleaned with the earlier version of the preprocessing (32 channels, common average of
the 32 recorded channels, ICA with 31 components, a component removed when its most probable ICLabel class is an
artifact with probability at least 0.8), applied to the 100 Hz cache.

Music models: linear least squares on +-1 labels evaluated with the AUC, on the same rows (first trial of every run
excluded): the category of the WAV (``D1``), and the category with the previous category and time bins of 5 s with
interactions (``D2``); the EEG beyond each music model is a two-stage model (gain in AUC).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable

import mne
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import periodogram, welch
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from crossstim.bcmi.preprocessing import ICLABEL_CLASSES

LABEL_THRESHOLDS = (3.0, 6.0)
REJECT_UV = 100.0
MUSIC_S, SUBTRIAL_S = 20.0, 1.0
NFFT = 200
BANDS = {"delta": [1.0, 4.0], "slow_theta": [4.0, 5.5], "fast_theta": [5.5, 7.0], "theta": [4.0, 7.0],
         "slow_alpha": [8.0, 10.0], "fast_alpha": [10.0, 12.0], "alpha": [8.0, 12.0], "sigma": [12.0, 14.0],
         "beta": [14.0, 30.0], "gamma": [30.0, 45.0]}
REGIONS = {"whole": "all", "frontal": ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"],
           "central": ["C3", "Cz", "C4", "CP5", "CP1", "CP2"], "parietal": ["P7", "P3", "Pz", "P4", "P8"],
           "occipital": ["O1", "O2"], "left_temporal": ["FT9", "T7", "TP9"], "right_temporal": ["FT10", "T8", "TP10"],
           "midline": ["Fz", "Cz", "Pz"],
           "left_hemisphere": ["FP1", "F7", "F3", "FT9", "FC5", "FC1", "T7", "C3", "TP9", "CP5", "CP1", "P7", "P3", "O1"],
           "right_hemisphere": ["FP2", "F4", "F8", "FC2", "FC6", "FT10", "C4", "T8", "CP2", "CP6", "TP10", "P4", "P8", "O2"]}
CLASSIFIER = {"degree": 2, "coef0": 1.0, "lams": np.logspace(-3, 2, 11), "n_splits": 10, "n_repeats": 10, "n_inner": 3}
EXTENSION = {"alphas": np.logspace(-1, 5, 13), "alphas_conf": np.logspace(-3, 5, 17), "n_splits": 10, "n_repeats": 10,
             "time_bins_s": [0, 5, 10, 15, 20]}
N_PERM = 500
SEED = 0
ARTEFACT_LABELS = ["muscle artifact", "eye blink", "heart beat", "line noise", "channel noise"]
PUBLISHED = {"ft_valence": 0.629, "ft_arousal": 0.624}
GRAM_MIN_FEATURES = 4096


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


def thin_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD ``X = U diag(s) Vt``.

    For very wide matrices (``p > n`` and ``p >= GRAM_MIN_FEATURES``) the dual form is used: eigenvalues of ``X X^T``
    (n x n), ``Vt = U^T X / s``, without the directions of null singular value (which do not contribute to ridge).
    Below the threshold it is ``np.linalg.svd``.
    """
    n, p = X.shape
    if p <= n or p < GRAM_MIN_FEATURES:
        return np.linalg.svd(X, full_matrices=False)
    w, V = np.linalg.eigh(X @ X.T)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    keep = w > max(w[0], 0.0) * n * np.finfo(float).eps
    s = np.sqrt(w[keep])
    U = V[:, keep]
    return U, s, (U.T @ X) / s[:, None]


def _svd_parts(X: np.ndarray, Y: np.ndarray):
    U, s, Vt = thin_svd(X)
    return s, Vt, U.T @ Y


def nested_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    runs: np.ndarray,
    alphas: np.ndarray,
    n_outer: int,
    n_inner: int,
    seed: int,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    purge: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Out-of-fold predictions. Returns ``ridge`` (predicted deviation within run), ``base`` (run mean of the fold)
    and the chosen ``alpha`` ``(n_folds, m)``.

    ``folds`` (optional) replaces the outer folds grouped by ``groups``; the inner folds remain grouped by ``groups``.
    Every row must appear in at most one test fold. ``purge`` (optional): ``purge(train_idx, test_idx)`` returns the
    training rows without, e.g., the companion segment of the test trials; it applies to the outer folds built here and
    to all inner folds.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    groups, runs = np.asarray(groups), np.asarray(runs)
    n, m = Y.shape
    ridge, base = np.zeros((n, m)), np.zeros((n, m))
    chosen = []
    if folds is None:
        folds = grouped_folds(groups, n_outer, seed)
        if purge is not None:
            folds = [(purge(tr, te), te) for tr, te in folds]
    for f_idx, (tr, te) in enumerate(folds):
        err = np.zeros((len(alphas), m))
        for a_rel, b_rel in grouped_folds(groups[tr], n_inner, seed + 1000 + f_idx):
            ia, ib = tr[a_rel], tr[b_rel]
            if purge is not None:
                ia = purge(ia, ib)
            mu = X[ia].mean(axis=0)
            s, Vt, UtY = _svd_parts(X[ia] - mu, Y[ia] - run_means(Y, runs, ia, ia))
            XbV = (X[ib] - mu) @ Vt.T
            Yb = Y[ib] - run_means(Y, runs, ia, ib)
            for k, a in enumerate(alphas):
                err[k] += ((Yb - XbV @ ((s / (s**2 + a))[:, None] * UtY)) ** 2).sum(
                    axis=0
                )
        best = err.argmin(axis=0)
        chosen.append(np.asarray(alphas)[best])
        mu = X[tr].mean(axis=0)
        s, Vt, UtY = _svd_parts(X[tr] - mu, Y[tr] - run_means(Y, runs, tr, tr))
        XteV = (X[te] - mu) @ Vt.T
        for k in np.unique(best):
            cols = np.flatnonzero(best == k)
            ridge[np.ix_(te, cols)] = XteV @ (
                (s / (s**2 + alphas[k]))[:, None] * UtY[:, cols]
            )
        base[te] = run_means(Y, runs, tr, te)
    return {"ridge": ridge, "base": base, "alpha": np.vstack(chosen)}


def perm_pvalue(observed: float, null: np.ndarray) -> float:
    """p = (k + 1) / (n + 1), with k the number of null statistics at least as large as the observed one."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    return float((np.sum(null >= observed) + 1) / (null.size + 1))


def _ridge_coef(Xa: np.ndarray, Ya: np.ndarray, alpha_cols: np.ndarray) -> np.ndarray:
    """Ridge coefficients (X and Y already centered) with one penalty per column of ``Ya``."""
    U, s, Vt = thin_svd(Xa)
    UtY = U.T @ Ya
    B = np.zeros((Xa.shape[1], Ya.shape[1]))
    for a in np.unique(alpha_cols):
        cols = np.flatnonzero(alpha_cols == a)
        B[:, cols] = Vt.T @ ((s / (s**2 + a))[:, None] * UtY[:, cols])
    return B


def _select_alpha(Xa, Ra, Xb, Rb, alphas, err) -> None:
    """Accumulate in ``err[k, col]`` the squared error on ``b`` of the ridge ``Xa -> Ra``."""
    mu = Xa.mean(axis=0)
    U, s, Vt = thin_svd(Xa - mu)
    UtR = U.T @ Ra
    XbV = (Xb - mu) @ Vt.T
    for k, a in enumerate(alphas):
        err[k] += ((Rb - XbV @ ((s / (s**2 + a))[:, None] * UtR)) ** 2).sum(axis=0)


def two_stage_ridge(
    Xc: np.ndarray,
    Xm: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    runs: np.ndarray,
    alphas_c: np.ndarray,
    alphas_m: np.ndarray,
    n_outer: int,
    n_inner: int,
    seed: int,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    purge: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Two-stage model with separate penalties.

    In every outer fold (grouped as in :func:`nested_ridge`, targets centered within run with the training means):

    1. confound stage: ridge ``Xc -> Y`` with its own penalty per column, chosen by grouped inner cross-validation (a
       grid with a penalty close to 0 is equivalent to OLS);
    2. main stage: ridge ``Xm -> residuals of stage 1`` with its own penalty. In the inner cross-validation stage 1 is
       refitted on every split, so the choice of the penalty never sees the validation rows.

    The prediction is the sum of the two parts. Conservative for ``Xm``: the target is residualized on the confound, the
    features ``Xm`` are not, so the part of ``Xm`` correlated with ``Xc`` cannot take variance already assigned to the
    confound and the increment of ``Xm`` tends to be underestimated.

    Returns ``conf`` and ``main`` (out-of-fold predictions of the deviation within run of the two stages), ``total`` =
    ``conf`` + ``main``, ``base`` (run mean of the fold) and the penalties chosen per fold.
    """
    Xc, Xm, Y = (np.asarray(a, float) for a in (Xc, Xm, Y))
    if Y.ndim == 1:
        Y = Y[:, None]
    groups, runs = np.asarray(groups), np.asarray(runs)
    alphas_c, alphas_m = np.asarray(alphas_c, float), np.asarray(alphas_m, float)
    n, m = Y.shape
    conf, main, base = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
    ach, amh = [], []
    if folds is None:
        folds = grouped_folds(groups, n_outer, seed)
        if purge is not None:
            folds = [(purge(tr, te), te) for tr, te in folds]
    for f_idx, (tr, te) in enumerate(folds):
        inner = [
            (tr[a], tr[b])
            for a, b in grouped_folds(groups[tr], n_inner, seed + 1000 + f_idx)
        ]
        if purge is not None:
            inner = [(purge(ia, ib), ib) for ia, ib in inner]
        err_c = np.zeros((len(alphas_c), m))
        for ia, ib in inner:
            _select_alpha(
                Xc[ia],
                Y[ia] - run_means(Y, runs, ia, ia),
                Xc[ib],
                Y[ib] - run_means(Y, runs, ia, ib),
                alphas_c,
                err_c,
            )
        a_c = alphas_c[err_c.argmin(axis=0)]
        err_m = np.zeros((len(alphas_m), m))
        for ia, ib in inner:
            Ra, Rb = Y[ia] - run_means(Y, runs, ia, ia), Y[ib] - run_means(
                Y, runs, ia, ib
            )
            mu = Xc[ia].mean(axis=0)
            Bc = _ridge_coef(Xc[ia] - mu, Ra, a_c)
            _select_alpha(
                Xm[ia],
                Ra - (Xc[ia] - mu) @ Bc,
                Xm[ib],
                Rb - (Xc[ib] - mu) @ Bc,
                alphas_m,
                err_m,
            )
        a_m = alphas_m[err_m.argmin(axis=0)]
        Rtr = Y[tr] - run_means(Y, runs, tr, tr)
        mu_c, mu_m = Xc[tr].mean(axis=0), Xm[tr].mean(axis=0)
        Bc = _ridge_coef(Xc[tr] - mu_c, Rtr, a_c)
        Bm = _ridge_coef(Xm[tr] - mu_m, Rtr - (Xc[tr] - mu_c) @ Bc, a_m)
        conf[te] = (Xc[te] - mu_c) @ Bc
        main[te] = (Xm[te] - mu_m) @ Bm
        base[te] = run_means(Y, runs, tr, te)
        ach.append(a_c)
        amh.append(a_m)
    return {"conf": conf, "main": main, "total": conf + main, "base": base, "alpha_c": np.vstack(ach), "alpha_m": np.vstack(amh)}


def repeated_group_folds(
    groups: np.ndarray, n_splits: int, n_repeats: int, seed: int
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """``n_repeats`` independent grouped partitions (seed + r)."""
    groups = np.asarray(groups)
    k = min(n_splits, len(np.unique(groups)))
    return [
        list(
            GroupKFold(n_splits=k, shuffle=True, random_state=seed + r).split(
                np.zeros(len(groups)), groups=groups
            )
        )
        for r in range(n_repeats)
    ]


def poly_kernel(A: np.ndarray, B: np.ndarray, degree: int, coef0: float) -> np.ndarray:
    """k(x, y) = (x.y / n_features + coef0) ** degree."""
    return (A @ B.T / A.shape[1] + coef0) ** degree


def _centre(K_tr: np.ndarray, K_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center the training kernel (H K H) and the test kernel with respect to the training mean."""
    col = K_tr.mean(axis=0)
    tot = col.mean()
    K_trc = K_tr - col[None, :] - col[:, None] + tot
    K_tec = K_te - col[None, :] - K_te.mean(axis=1, keepdims=True) + tot
    return K_trc, K_tec


def _standardise(X: np.ndarray, tr: np.ndarray) -> np.ndarray:
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def _krr_predict(
    K_trc: np.ndarray, K_tec: np.ndarray, Y_trc: np.ndarray, lam_cols: np.ndarray
) -> np.ndarray:
    """Centered predictions on the test rows for one penalty per column (shared eigendecomposition)."""
    w, V = np.linalg.eigh(K_trc)
    w = np.maximum(w, 0.0)
    VtY = V.T @ Y_trc
    KV = K_tec @ V
    out = np.empty((K_tec.shape[0], Y_trc.shape[1]))
    for lam in np.unique(lam_cols):
        cols = np.flatnonzero(lam_cols == lam)
        out[:, cols] = KV @ (VtY[:, cols] / (w + lam)[:, None])
    return out


def kernel_ridge_scores(
    X: np.ndarray,
    Y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    lambdas_rel: np.ndarray,
    degree: int = 2,
    coef0: float = 1.0,
    n_inner: int = 3,
    seed: int = 0,
    return_intercept: bool = False,
) -> tuple[np.ndarray, ...]:
    """Out-of-fold scores ``(n, m)`` for a partition ``folds`` (one repetition).

    For every outer fold: standardization on the training rows, centered polynomial kernel, centered targets (unpenalized
    bias, as the LS-SVM); penalty = ``lambdas_rel`` times the mean of the diagonal of the centered kernel, chosen per
    column by grouped inner cross-validation. Also returns the chosen relative penalties ``(n_folds, m)`` and, with
    ``return_intercept``, the intercept of the fold for every row ``(n, m)`` (mean of the training labels).

    AUC: the pooled scores contain the fold intercept, anticorrelated with the share of positives in the test fold when
    the folds are grouped and the classes unbalanced, which biases the pooled AUC downwards even under the null; the AUC
    uses ``scores - intercept`` (the kernel part, which orders the rows within the fold).
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    groups = np.asarray(groups)
    lambdas_rel = np.asarray(lambdas_rel, float)
    scores = np.zeros(Y.shape)
    intercept = np.zeros(Y.shape)
    chosen = []
    for f_idx, (tr, te) in enumerate(folds):
        Xs = _standardise(X, tr)
        err = np.zeros((len(lambdas_rel), Y.shape[1]))
        for a_rel, b_rel in grouped_folds(groups[tr], n_inner, seed + 1000 + f_idx):
            ia, ib = tr[a_rel], tr[b_rel]
            Xi = _standardise(X, ia)
            K_ac, K_bc = _centre(
                poly_kernel(Xi[ia], Xi[ia], degree, coef0),
                poly_kernel(Xi[ib], Xi[ia], degree, coef0),
            )
            ym = Y[ia].mean(axis=0)
            scale = float(np.mean(np.diag(K_ac)))
            w, V = np.linalg.eigh(K_ac)
            w = np.maximum(w, 0.0)
            VtY = V.T @ (Y[ia] - ym)
            KV = K_bc @ V
            for k, lr in enumerate(lambdas_rel):
                pred = KV @ (VtY / (w + lr * scale)[:, None]) + ym
                err[k] += ((Y[ib] - pred) ** 2).sum(axis=0)
        best = lambdas_rel[err.argmin(axis=0)]
        chosen.append(best)
        K_trc, K_tec = _centre(
            poly_kernel(Xs[tr], Xs[tr], degree, coef0),
            poly_kernel(Xs[te], Xs[tr], degree, coef0),
        )
        ym = Y[tr].mean(axis=0)
        scale = float(np.mean(np.diag(K_trc)))
        scores[te] = _krr_predict(K_trc, K_tec, Y[tr] - ym, best * scale) + ym
        intercept[te] = ym
    if return_intercept:
        return scores, np.vstack(chosen), intercept
    return scores, np.vstack(chosen)


def label_vector_permutations(
    units: np.ndarray, order: np.ndarray, n_perm: int, seed: int
) -> tuple[np.ndarray, float]:
    """Indices ``(n_perm, n)``: row i receives the label of row ``idx[p, i]``.

    The units (trials) exchange whole label vectors, in the order ``order`` within the unit. Donors with the same number
    of rows are preferred (permutation within groups of equal length); units of unique length form a residual group in
    which the vector of the donor is truncated or repeated cyclically. Also returns the share of units in the residual
    group.
    """
    rng = np.random.default_rng(seed)
    units, order = np.asarray(units), np.asarray(order)
    members = {}
    for u in np.unique(units):
        idx = np.flatnonzero(units == u)
        members[u] = idx[np.argsort(order[idx], kind="stable")]
    by_len: dict[int, list] = defaultdict(list)
    for u, idx in members.items():
        by_len[len(idx)].append(u)
    pools = [us for us in by_len.values() if len(us) >= 2]
    residual = [us[0] for us in by_len.values() if len(us) == 1]
    if len(residual) >= 2:
        pools.append(residual)
    out = np.tile(np.arange(len(units)), (n_perm, 1))
    for p in range(n_perm):
        for us in pools:
            perm = rng.permutation(len(us))
            for u, d in zip(us, (us[i] for i in perm), strict=True):
                mu, md = members[u], members[d]
                out[p, mu] = md[np.arange(len(mu)) % len(md)]
    return out, len(residual) / max(len(members), 1)


def binary_metrics(scores: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Per column: accuracy (score >= 0 -> +1), balanced accuracy and AUC (Mann-Whitney)."""
    S = np.asarray(scores, float)
    Y = np.asarray(Y, float)
    S = S[:, None] if S.ndim == 1 else S
    Y = Y[:, None] if Y.ndim == 1 else Y
    if Y.shape[1] == 1 and S.shape[1] > 1:
        Y = np.repeat(Y, S.shape[1], axis=1)
    if Y.shape != S.shape:
        raise ValueError(f"scores {S.shape} and labels {Y.shape} do not match")
    pos = Y > 0
    pred_pos = S >= 0
    acc = (pred_pos == pos).mean(axis=0)
    n_pos, n_neg = pos.sum(axis=0), (~pos).sum(axis=0)
    tpr = (pred_pos & pos).sum(axis=0) / np.maximum(n_pos, 1)
    tnr = (~pred_pos & ~pos).sum(axis=0) / np.maximum(n_neg, 1)
    R = rankdata(S, axis=0)
    auc = ((R * pos).sum(axis=0) - n_pos * (n_pos + 1) / 2) / np.maximum(
        n_pos * n_neg, 1
    )
    return {"accuracy": acc, "balanced_accuracy": (tpr + tnr) / 2, "auc": auc}


def raw_array(
    eeg_uv: np.ndarray,
    ch_names: list[str],
    sfreq: float,
    montage: str = "standard_1005",
) -> mne.io.RawArray:
    """RawArray (V) from cache data ``(n, ch)`` in uV."""
    info = mne.create_info(list(ch_names), float(sfreq), "eeg")
    raw = mne.io.RawArray(np.asarray(eeg_uv, float).T * 1e-6, info, verbose="error")
    raw.set_montage(
        mne.channels.make_standard_montage(montage), match_case=False, verbose="error"
    )
    return raw


def clean_eeg(
    raw: mne.io.BaseRaw, ica, exclude: list[int], l_freq: float, h_freq: float
) -> np.ndarray:
    """Data ``(ch, n)`` in V: band-pass ``l_freq``-``h_freq``, common average, ICA without ``exclude``."""
    filt = filtered_avg_ref(raw, l_freq, h_freq)
    if ica is None:
        return filt.get_data()
    return ica.apply(filt.copy(), exclude=list(exclude), verbose="error").get_data()


def window_bandpower(
    data: np.ndarray,
    sfreq: float,
    windows: list[tuple[int, int]],
    bands: dict[str, list[float]],
    method: str = "welch",
    window_s: float = 2.0,
    overlap: float = 0.5,
    nfft: int | None = None,
    reduce: str = "sum",
) -> np.ndarray:
    """Linear band power ``(n_win, n_ch, n_bands)`` on windows ``(start, n)``.

    - ``method="welch"``: Welch with windows of ``window_s`` (``reduce="sum"`` gives the integral of the PSD);
    - ``method="periodogram"``: Hann periodogram on the whole window (``nfft`` for zero padding), for short sub-trials.

    ``reduce="mean"`` gives the mean band power (mean of the bins), ``"sum"`` the integral.
    """
    out = np.empty((len(windows), data.shape[0], len(bands)))
    for k, (s, n) in enumerate(windows):
        seg = data[:, s : s + n]
        if method == "welch":
            nper = min(int(round(window_s * sfreq)), n)
            f, P = welch(
                seg, fs=sfreq, nperseg=nper, noverlap=int(nper * overlap), axis=-1
            )
        elif method == "periodogram":
            f, P = periodogram(seg, fs=sfreq, window="hann", nfft=nfft, axis=-1)
        else:
            raise ValueError(method)
        df = f[1] - f[0]
        for b, (lo, hi) in enumerate(bands.values()):
            m = (f >= lo) & (f <= hi)
            out[k, :, b] = (
                P[:, m].sum(axis=1) * df if reduce == "sum" else P[:, m].mean(axis=1)
            )
    return out


def region_mean(
    power: np.ndarray, ch_names: list[str], regions: dict[str, list[str] | str]
) -> tuple[np.ndarray, list[str]]:
    """Mean of the linear power over the channels of every region: ``(n_win, n_regions, n_bands)``.

    Channels absent from the montage (e.g. POz) are ignored; ``"all"`` means every channel.
    """
    idx = {c: i for i, c in enumerate(ch_names)}
    names, out = [], []
    for name, chs in regions.items():
        sel = (
            list(range(len(ch_names)))
            if chs == "all"
            else [idx[c] for c in chs if c in idx]
        )
        if not sel:
            raise ValueError(f"region {name} has no channel in the montage")
        names.append(name)
        out.append(power[:, sel, :].mean(axis=1))
    return np.stack(out, axis=1), names


def wil_greater(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (
        float(stats.wilcoxon(x, alternative="greater").pvalue)
        if x.size >= 3 and not np.allclose(x, 0)
        else np.nan
    )


def labels(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """+1 high (> hi), -1 low (< lo), 0 neutral."""
    return np.where(v > hi, 1.0, np.where(v < lo, -1.0, 0.0))


def repeated_metrics(X, Y, groups, fold_sets, cl, seed, select_k=None) -> dict:
    """Kernel ridge on all repetitions; metrics averaged over the repetitions, per column.

    Accuracy and balanced accuracy on the complete scores (threshold 0, as the decision of the LS-SVM); AUC on the scores
    without the fold intercept (see :func:`kernel_ridge_scores`).
    """
    acc, bal, auc = [], [], []
    for r, folds in enumerate(fold_sets):
        S, B = np.zeros(Y.shape), np.zeros(Y.shape)
        if select_k is None:
            S, _, B = kernel_ridge_scores(
                X,
                Y,
                groups,
                folds,
                cl["lams"],
                cl["degree"],
                cl["coef0"],
                cl["n_inner"],
                seed + r,
                return_intercept=True,
            )
        else:
            for f, (tr, te) in enumerate(folds):
                xs = X[tr]
                rr = np.abs(
                    [
                        (
                            np.corrcoef(xs[:, j], Y[tr, 0])[0, 1]
                            if xs[:, j].std() > 0
                            else 0.0
                        )
                        for j in range(X.shape[1])
                    ]
                )
                sel = np.argsort(-np.nan_to_num(rr))[:select_k]
                s1, _, b1 = kernel_ridge_scores(X[:, sel], Y, groups, [(tr, te)], cl["lams"], cl["degree"], cl["coef0"], cl["n_inner"],
                                                seed + 100 * r + f, return_intercept=True)
                S[te], B[te] = s1[te], b1[te]
        m = binary_metrics(S, Y)
        acc.append(m["accuracy"])
        bal.append(m["balanced_accuracy"])
        auc.append(binary_metrics(S - B, Y)["auc"])
    return {
        "accuracy": np.mean(acc, axis=0),
        "balanced_accuracy": np.mean(bal, axis=0),
        "auc": np.mean(auc, axis=0),
    }


def filtered_avg_ref(raw: mne.io.BaseRaw, l_freq: float, h_freq: float) -> mne.io.BaseRaw:
    """Filtered copy referenced to the common average."""
    out = raw.copy().filter(l_freq, h_freq, verbose="error")
    out.set_eeg_reference("average", projection=False, verbose="error")
    return out


def components_to_remove(probs: np.ndarray, remove_labels: list[str], threshold: float) -> list[int]:
    """Components whose most probable label is in ``remove_labels`` with probability at least ``threshold``."""
    best = probs.argmax(axis=1)
    return [int(k) for k in range(probs.shape[0])
            if ICLABEL_CLASSES[best[k]] in remove_labels and probs[k, best[k]] >= threshold]


def fit_earlier_ica(run: str):
    """ICA of the earlier preprocessing: 32 channels at 250 Hz, 1-100 Hz, common average, 31 components, seed 0."""
    from crossstim.bcmi.preprocessing import iclabel_probs, load_run

    raw, _meta, _fs = load_run(run)
    ri = filtered_avg_ref(raw, 1.0, 100.0)
    ica = mne.preprocessing.ICA(n_components=len(ri.ch_names) - 1, method="picard",
                                fit_params={"ortho": False, "extended": True}, max_iter="auto", random_state=0,
                                verbose="error")
    ica.fit(ri, verbose="error")
    probs = iclabel_probs(ri, ica, "onnx")
    return ica, components_to_remove(probs, ARTEFACT_LABELS, 0.8)


def subtrials(run: str, ica, exclude: list[int]) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Sub-trials of 1 s in the first 20 s of every calibration segment: maximum |EEG|, mean FEELTRACE, band powers."""
    from crossstim.bcmi.data.cache import load_segments, raw100_dir
    from crossstim.bcmi.data.feeltrace import FT_MAX, step_decode

    z = np.load(raw100_dir() / "calibration" / f"{run}.npz")
    meta = json.loads(str(z["meta"]))
    fs, ratio = meta["fs"], int(round(meta["fs_native"] / meta["fs"]))
    chs = meta["eeg_channels"]
    data = clean_eeg(raw_array(z["eeg"], chs, fs), ica, exclude, 1.0, 45.0)
    segs = load_segments(run)
    va1 = step_decode(z["va1_idx"], z["va1_val"], meta["n_native"])
    ar = FT_MAX - step_decode(z["va2_idx"], z["va2_val"], meta["n_native"])
    L, n_sub = int(SUBTRIAL_S * fs), int(MUSIC_S / SUBTRIAL_S)
    subw, nat = [], []
    for s in segs:
        a = int(round(s["start"] / ratio))
        for k in range(n_sub):
            subw.append((a + k * L, L))
            nat.append((int(s["start"]) + k * L * ratio, L * ratio, s["segment_id"], k))
    bp = window_bandpower(data, fs, subw, BANDS, "periodogram", nfft=NFFT, reduce="mean")
    rows = [{"segment_id": sid, "k": k, "maxabs_uv": float(np.abs(data[:, a : a + n]).max() * 1e6),
             "ft_valence": float(va1[na : na + nn].mean()), "ft_arousal": float(ar[na : na + nn].mean())}
            for (a, n), (na, nn, sid, k) in zip(subw, nat, strict=True)]
    return pd.DataFrame(rows), bp, chs


def category_blocks(d: pd.DataFrame, bins: np.ndarray) -> dict[str, np.ndarray]:
    """Music models ``D1`` (category of the WAV) and ``D2`` (with the previous category and time bins, interactions)."""
    B = np.eye(len(bins) - 1)[d.bin.to_numpy()]
    cats = sorted(set(d.stimulus.str.extract(r"^([a-z]+)", expand=False)) |
                  set(d.prev_stimulus.str.extract(r"^([a-z]+)", expand=False)))
    cat = pd.get_dummies(pd.Categorical(d.stimulus.str.extract(r"^([a-z]+)", expand=False), categories=cats)).to_numpy(float)
    pcat = pd.get_dummies(pd.Categorical(d.prev_stimulus.str.extract(r"^([a-z]+)", expand=False),
                                         categories=cats)).to_numpy(float)

    def inter(A):
        return np.hstack([A * B[:, [j]] for j in range(B.shape[1])])

    return {"D1": cat, "D2": np.hstack([cat, pcat, B, inter(cat), inter(pcat)])}


def replicate_subject(ss: pd.DataFrame, F: np.ndarray, target: str, si: int, n_perm: int = N_PERM) -> dict:
    """Within-subject replication for one participant and target: accuracy, balanced accuracy, AUC and chance."""
    lo, hi = LABEL_THRESHOLDS
    ss = ss.copy()
    ss["y"] = labels(ss[target].to_numpy(), lo, hi)
    ss = ss[ss.y != 0]
    idx = ss.index.to_numpy()
    y = ss.y.to_numpy()
    groups, units = ss.group.to_numpy(), ss.trial_id.to_numpy()
    fold_sets = repeated_group_folds(groups, CLASSIFIER["n_splits"], CLASSIFIER["n_repeats"], SEED + 1000 * si)
    pidx, resid = label_vector_permutations(units, ss.k.to_numpy(), n_perm, SEED + 7 * si)
    Y = np.column_stack([y] + [y[i] for i in pidx])
    m = repeated_metrics(F[idx], Y, groups, fold_sets, CLASSIFIER, SEED + 10 * si)
    null = m["accuracy"][1:]
    return {"target": target, "n_used": len(ss), "n_trials": int(ss.trial_id.nunique()),
            "majority_rate": float(max((y > 0).mean(), (y < 0).mean())), "accuracy": m["accuracy"][0],
            "balanced_accuracy": m["balanced_accuracy"][0], "auc": m["auc"][0], "chance_perm": float(null.mean()),
            "p_perm": perm_pvalue(m["accuracy"][0], null), "perm_residual_unit_frac": resid}


def music_models_subject(se: pd.DataFrame, F: np.ndarray, target: str, si: int) -> dict:
    """AUC of the music models and of the EEG beyond them for one participant and target (``se``: rows with a previous trial)."""
    lo, hi = LABEL_THRESHOLDS
    se = se.copy()
    se["y"] = labels(se[target].to_numpy(), lo, hi)
    se = se[se.y != 0]
    Xe = F[se.index.to_numpy()]
    Xe = (Xe - Xe.mean(axis=0)) / Xe.std(axis=0)
    blocks = category_blocks(se, np.asarray(EXTENSION["time_bins_s"], float))
    fs_e = repeated_group_folds(se.group.to_numpy(), EXTENSION["n_splits"], EXTENSION["n_repeats"], SEED + 1000 * si)
    er = {"target": target, "n_rows": len(se), "n_trials": int(se.trial_id.nunique())}
    for name, Xc in blocks.items():
        a = _linear_auc(Xc, Xe, se.y.to_numpy(), se.group.to_numpy(), fs_e, SEED + 10 * si)
        er[f"auc_{name}"], er[f"auc_{name}_eeg"] = a["auc_conf"], a["auc_total"]
        er[f"dauc_eeg_given_{name}"] = a["auc_total"] - a["auc_conf"]
    return er


def _linear_auc(Xc, Xm, y, groups, fold_sets, seed) -> dict:
    """AUC averaged over the repetitions of the music model alone and of the music model followed by the EEG."""
    zeros = np.zeros(len(y))
    out = {"auc_conf": [], "auc_total": []}
    for r, folds in enumerate(fold_sets):
        ts = two_stage_ridge(Xc, Xm, y, groups, zeros, EXTENSION["alphas_conf"], EXTENSION["alphas"], len(folds), 3,
                             seed + r, folds=folds)
        out["auc_conf"].append(binary_metrics(ts["conf"], y)["auc"][0])
        out["auc_total"].append(binary_metrics(ts["total"], y)["auc"][0])
    return {k: float(np.mean(v)) for k, v in out.items()}
