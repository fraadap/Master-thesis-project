"""Positive control: the EEG follows the amplitude envelope of the music.

- Forward model: temporal response function from the envelope and its onsets to the EEG (lags -200 to +600 ms),
  ridge regression with the penalty from an inner cross-validation, outer folds grouped by stimulus, per participant.
  The metric is the correlation between predicted and recorded EEG on the pooled test trials, averaged over the
  fronto-central channels; the null swaps the stimuli between trials of the same participant (200 permutations in
  calibration), refitting the whole pipeline.
- Identification: a backward decoder reconstructs the envelope (1-8 Hz, shifted by the latency of the response) from
  the EEG (lags 0-400 ms at 50 Hz); for every calibration trial its out-of-fold reconstruction (the decoder never saw
  the trial nor its WAV) chooses between the true WAV and two decoys of the same category (20 draws); accuracy against
  1/3, with a binomial test on one fixed draw per trial.

The EEG is the signal of the final pipeline (33 channels, common average, cleaned with its ICA and the chosen rule)
filtered between 1 and 8 Hz on the continuous run, resampled to 100 Hz and z-scored per run and channel.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import stats
from scipy.fft import next_fast_len
from scipy.signal import butter, filtfilt, hilbert, resample_poly
from sklearn.model_selection import GroupKFold

from crossstim.bcmi import paths

FRONTOCENTRAL = ["F3", "Fz", "F4", "FC1", "FC2", "C3", "Cz", "C4"]
TRIAL_S = {"calibration": 20.0, "training": 40.0}
FS_ENV = 100
LAGS_MS = (-200, 600)
LAMBDAS_FORWARD = np.logspace(-4, 2, 13)
WINDOWS = {"primary": {"calibration": (1.0, 20.0), "training": (1.0, 40.0)},
           "secondary": {"calibration": (0.0, 20.0), "training": (0.0, 40.0)}}
N_OUTER, N_INNER = 5, 3
N_PERM = {"calibration": 200, "training": 100}
LATENCY_CANONICAL_MS, LATENCY_CLIP_MS = 100, (-100, 400)
BACKWARD = {"lags_ms": (0, 400), "decimate_to_hz": 50, "envelope_band": (1.0, 8.0),
            "lambdas": np.logspace(-3, 3, 13), "n_decoys": 2, "n_draws": 20, "binomial_draw": 0, "chance": 1 / 3}
SEED = 0


def wav_envelope(
    path: Path, sfreq_out: int = 100, compression: float = 0.6, lowpass_hz: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """Broadband envelope and onsets of a WAV at ``sfreq_out`` Hz.

    Mono (mean of the channels) -> magnitude of the analytic signal (Hilbert, fast FFT length with zero padding) ->
    ``** compression`` -> ``resample_poly`` (anti-aliasing FIR) to ``sfreq_out`` -> zero-phase Butterworth low-pass of
    order 4 at ``lowpass_hz``. The onsets are the half-wave rectified derivative of the envelope (units per second).
    """
    x, sr = sf.read(str(path), always_2d=True)
    x = x.mean(axis=1)
    # Hilbert at a fast FFT length (zero padding, then truncation): WAV lengths with large
    # prime factors make the full-length FFT slow and memory-hungry
    env = np.abs(hilbert(x, N=next_fast_len(len(x)))[: len(x)]) ** compression
    if sr % sfreq_out:
        raise ValueError(f"sample rate {sr} is not a multiple of {sfreq_out}")
    env = resample_poly(env, 1, sr // sfreq_out)
    b, a = butter(4, lowpass_hz / (sfreq_out / 2))
    env = filtfilt(b, a, env)
    onset = np.maximum(np.diff(env, prepend=env[0]), 0.0) * sfreq_out
    return env, onset


def grouped_folds(
    groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped folds (``GroupKFold`` with shuffling)."""
    groups = np.asarray(groups)
    k = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(gkf.split(np.zeros(len(groups)), groups=groups))


def lag_matrix(x: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """``(n, f)`` -> ``(n, f * len(lags))``; block j is x delayed by ``lags[j]`` samples.

    A positive lag k puts x[t - k] in row t (the stimulus precedes the response), a negative one x[t + |k|]; edges are
    zero.
    """
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n, f = x.shape
    out = np.zeros((n, f * len(lags)))
    for j, k in enumerate(lags):
        if k >= 0:
            out[k:, j * f : (j + 1) * f] = x[: n - k] if k < n else 0.0
        else:
            out[: n + k, j * f : (j + 1) * f] = x[-k:]
    return out


def _solve(Sxx: np.ndarray, Sxy: np.ndarray, lams_rel: np.ndarray) -> list[np.ndarray]:
    """Ridge solution for every penalty = ``lams_rel`` times the mean of the diagonal of ``Sxx`` (training rows)."""
    lams = np.asarray(lams_rel, float) * float(np.trace(Sxx)) / Sxx.shape[0]
    w, V = np.linalg.eigh(Sxx)
    VtS = V.T @ Sxy
    return [V @ (VtS / (np.maximum(w, 0) + lam)[:, None]) for lam in lams]


class _Stacks:
    """Stacked sufficient statistics: per stimulus (Gram matrix, column sums) and per EEG trial (sums, sums of
    squares). The cross products stimulus x EEG are computed per mapping.
    """

    def __init__(self, X: list[np.ndarray], Y: list[np.ndarray]):
        self.X = np.stack(X)  # (n_stim, n, p)
        self.Y = np.stack(Y)  # (n_trial, n, ch)
        self.G = np.einsum("snp,snq->spq", self.X, self.X)
        self.xs = self.X.sum(axis=1)
        self.ys = self.Y.sum(axis=1)
        self.yy = (self.Y**2).sum(axis=1)
        self.n = self.Y.shape[1]

    def cross(self, sof: np.ndarray) -> np.ndarray:
        """``(n_trial, p, ch)``: X[sof[t]]' Y[t] for every trial t."""
        return np.matmul(self.X[sof].transpose(0, 2, 1), self.Y)


def _sums(st: _Stacks, sof: np.ndarray, C: np.ndarray, idx: np.ndarray) -> dict:
    s = sof[idx]
    return {"G": st.G[s].sum(axis=0), "xs": st.xs[s].sum(axis=0), "ys": st.ys[idx].sum(axis=0), "yy": st.yy[idx].sum(axis=0),
            "C": C[idx].sum(axis=0), "n": st.n * len(idx)}


def _fit_sums(S: dict, lams_rel: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    N, xs, ys = S["n"], S["xs"], S["ys"]
    Sxx = S["G"] - np.outer(xs, xs) / N
    Sxy = S["C"] - np.outer(xs, ys) / N
    return [(b, ys / N - (xs / N) @ b) for b in _solve(Sxx, Sxy, lams_rel)]


def _eval_sums(S: dict, beta: np.ndarray, c: np.ndarray):
    """(sum y, sum y^2, sum yhat, sum yhat^2, sum yhat*y, n) per channel on the trials of ``S``."""
    n, xs = S["n"], S["xs"]
    syh = xs @ beta + n * c
    syhh = (
        np.einsum("pc,pq,qc->c", beta, S["G"], beta, optimize=True)
        + 2 * c * (xs @ beta)
        + n * c**2
    )
    syhy = np.einsum("pc,pc->c", beta, S["C"]) + c * S["ys"]
    return S["ys"], S["yy"], syh, syhh, syhy, n


def _sse(ev) -> float:
    sy, syy, syh, syhh, syhy, _ = ev
    return float(np.sum(syy - 2 * syhy + syhh))


def forward_trf_cv(
    stims: list[np.ndarray],
    eegs: list[np.ndarray],
    stim_of_trial: np.ndarray,
    groups: np.ndarray,
    lags: np.ndarray,
    rows: np.ndarray,
    lambdas_rel: np.ndarray,
    n_outer: int,
    n_inner: int,
    seed: int,
    mappings: np.ndarray | None = None,
) -> dict:
    """Forward TRF with grouped cross-validation and a null by swapping stimuli.

    ``stims[u]`` unique stimulus ``(n, f)``; ``eegs[t]`` EEG of trial t ``(n, ch)``; ``stim_of_trial[t]`` index of the
    stimulus of the trial; ``rows`` rows of the analysis window (fit and evaluation). ``mappings`` ``(m, n_trials)``: in
    mapping k trial t is paired with the stimulus of trial ``mappings[k, t]`` (row 0 = identity). Outer and inner folds
    are grouped by ``groups`` (true stimulus of the trial) and identical for all mappings; the penalty is chosen again
    for every mapping (whole pipeline). Returns ``r`` ``(m, ch)`` (correlation on the pooled test trials) and ``lam``
    ``(m, n_folds)`` (chosen relative penalties).
    """
    st = _Stacks(
        [lag_matrix(s, lags)[rows] for s in stims],
        [np.asarray(e, float)[rows] for e in eegs],
    )
    stim_of_trial = np.asarray(stim_of_trial)
    if mappings is None:
        mappings = np.arange(len(eegs))[None, :]
    folds = grouped_folds(groups, n_outer, seed)
    inner = [
        [(tr[a], tr[b]) for a, b in grouped_folds(groups[tr], n_inner, seed + 1000 + f)]
        for f, (tr, _) in enumerate(folds)
    ]
    lams = np.asarray(lambdas_rel, float)
    r_out = np.zeros((len(mappings), st.Y.shape[2]))
    lam_out = np.zeros((len(mappings), len(folds)))
    for m, mp in enumerate(mappings):
        sof = stim_of_trial[np.asarray(mp)]
        C = st.cross(sof)
        tot = None
        for f, (tr, te) in enumerate(folds):
            err = np.zeros(len(lams))
            for ia, ib in inner[f]:
                Sb = _sums(st, sof, C, ib)
                for k, (b, c) in enumerate(_fit_sums(_sums(st, sof, C, ia), lams)):
                    err[k] += _sse(_eval_sums(Sb, b, c))
            k = int(np.argmin(err))
            lam_out[m, f] = lams[k]
            b, c = _fit_sums(_sums(st, sof, C, tr), lams[k : k + 1])[0]
            ev = _eval_sums(_sums(st, sof, C, te), b, c)
            tot = list(ev) if tot is None else [tot[i] + ev[i] for i in range(6)]
        sy, syy, syh, syhh, syhy, n = tot
        cov = syhy - syh * sy / n
        vy, vh = syy - sy**2 / n, syhh - syh**2 / n
        r_out[m] = cov / np.sqrt(np.maximum(vy * vh, 1e-300))
    return {"r": r_out, "lam": lam_out}


def fit_forward(
    stims, eegs, stim_of_trial, groups, lags, rows, lambdas_rel, n_inner, seed
) -> np.ndarray:
    """TRF on all trials (penalty by grouped cross-validation): coefficients ``(len(lags) * f, ch)``."""
    st = _Stacks(
        [lag_matrix(s, lags)[rows] for s in stims],
        [np.asarray(e, float)[rows] for e in eegs],
    )
    sof = np.asarray(stim_of_trial)
    C = st.cross(sof)
    lams = np.asarray(lambdas_rel, float)
    err = np.zeros(len(lams))
    for a, b_ in grouped_folds(groups, n_inner, seed):
        Sb = _sums(st, sof, C, b_)
        for k, (b, c) in enumerate(_fit_sums(_sums(st, sof, C, a), lams)):
            err[k] += _sse(_eval_sums(Sb, b, c))
    k = int(np.argmin(err))
    return _fit_sums(_sums(st, sof, C, np.arange(len(eegs))), lams[k : k + 1])[0][0]


def _gram(Z, e):
    return Z.T @ Z, Z.T @ e, Z.sum(axis=0), e.sum(), float(e @ e), len(e)


def _bw_fit(stats: list, idx, lams):
    G = sum(stats[i][0] for i in idx)
    Ze = sum(stats[i][1] for i in idx)
    zs = sum(stats[i][2] for i in idx)
    es = sum(stats[i][3] for i in idx)
    n = sum(stats[i][5] for i in idx)
    Sxx = G - np.outer(zs, zs) / n
    Sxy = (Ze - zs * es / n)[:, None]
    return [(b[:, 0], es / n - (zs / n) @ b[:, 0]) for b in _solve(Sxx, Sxy, lams)]


def backward_features(eeg: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """EEG ``(n, ch)`` -> forward-lagged features: row t holds EEG[t + tau], tau in ``lags`` (>= 0)."""
    return lag_matrix(eeg, -np.asarray(lags))


def backward_cv(
    Z: list[np.ndarray],
    env: list[np.ndarray],
    groups: np.ndarray,
    lambdas_rel,
    n_outer,
    n_inner,
    seed,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Out-of-fold reconstructions of the envelope per trial.

    The decoder of a trial never sees the trial nor the other trials of the same group (stimulus).
    """
    stats = [_gram(z, e) for z, e in zip(Z, env, strict=True)]
    lams = np.asarray(lambdas_rel, float)
    rec = [None] * len(Z)
    chosen = []
    for f, (tr, te) in enumerate(grouped_folds(groups, n_outer, seed)):
        err = np.zeros(len(lams))
        for a_rel, b_rel in grouped_folds(groups[tr], n_inner, seed + 1000 + f):
            fits = _bw_fit(stats, tr[a_rel], lams)
            for k, (b, c) in enumerate(fits):
                err[k] += sum(
                    float(np.sum((env[i] - Z[i] @ b - c) ** 2)) for i in tr[b_rel]
                )
        k = int(np.argmin(err))
        chosen.append(lambdas_rel[k])
        b, c = _bw_fit(stats, tr, lams[k : k + 1])[0]
        for i in te:
            rec[i] = Z[i] @ b + c
    return rec, np.array(chosen)


def fit_backward(
    Z, env, groups, lambdas_rel, n_inner, seed
) -> tuple[np.ndarray, float, float]:
    """Decoder on all trials (penalty by grouped cross-validation): (weights, intercept, relative penalty)."""
    stats = [_gram(z, e) for z, e in zip(Z, env, strict=True)]
    lams = np.asarray(lambdas_rel, float)
    err = np.zeros(len(lams))
    allidx = np.arange(len(Z))
    for a, b_ in grouped_folds(groups, n_inner, seed):
        for k, (b, c) in enumerate(_bw_fit(stats, allidx[a], lams)):
            err[k] += sum(
                float(np.sum((env[i] - Z[i] @ b - c) ** 2)) for i in allidx[b_]
            )
    k = int(np.argmin(err))
    b, c = _bw_fit(stats, allidx, lams[k : k + 1])[0]
    return b, c, float(lambdas_rel[k])


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else 0.0


def stimulus_array(
    envs: dict, key_env: str, key_on: str, n: int, scale: tuple[float, float]
) -> np.ndarray:
    e, o = np.zeros(n), np.zeros(n)
    ev, ov = envs[key_env][:n], envs[key_on][:n]
    e[: len(ev)], o[: len(ov)] = ev, ov
    return np.column_stack([e / scale[0], o / scale[1]])


def band_env(x: np.ndarray, fs: float, band: list[float]) -> np.ndarray:
    b, a = butter(2, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def shifted(env: np.ndarray, lat_samples: int, n: int) -> np.ndarray:
    """Envelope at the time of the marker: out[t] = env[t - lat] (zero before the start of the sound)."""
    out = np.zeros(n)
    if lat_samples >= 0:
        m = min(n - lat_samples, len(env))
        if m > 0:
            out[lat_samples : lat_samples + m] = env[:m]
    else:
        m = min(n, len(env) + lat_samples)
        out[:m] = env[-lat_samples : -lat_samples + m]
    return out


def category(wav: str) -> str:
    return Path(wav).stem.rstrip("0123456789")


def envelopes() -> dict[str, np.ndarray]:
    """Envelopes and onsets at 100 Hz of every WAV, plus the mean over the variants of every training pair.

    The truncated file ``3-8_1`` contributes only up to its end (17.83 s).
    """
    from crossstim.bcmi.data.audio_identity import stimulus_files

    envs = {}
    for phase in paths.PHASES:
        for f in stimulus_files(phase):
            e, o = wav_envelope(f, FS_ENV, 0.6, 30.0)
            envs[f"env|{f.name}"], envs[f"onset|{f.name}"] = e.astype(np.float32), o.astype(np.float32)
    pairs = sorted({k.split("|")[1].split("_")[0] for k in envs if k.startswith("env|") and "-" in k})
    for pr in pairs:
        for kind in ("env", "onset"):
            vs = [envs[f"{kind}|{pr}_{v}.wav"] for v in (1, 2, 3) if f"{kind}|{pr}_{v}.wav" in envs]
            n = max(len(v) for v in vs)
            M = np.full((len(vs), n), np.nan)
            for i, v in enumerate(vs):
                M[i, : len(v)] = v
            envs[f"{kind}_mean|{pr}"] = np.nanmean(M, axis=0).astype(np.float32)
    return envs


def clean_100hz(run: str, band: tuple[float, float] = (1.0, 8.0)) -> tuple[np.ndarray, list[str]]:
    """Signal of the final pipeline, band-passed, at 100 Hz, z-scored per channel over the run: ``(33, n)``."""
    import mne

    from crossstim.bcmi.preprocessing import backprojection, car_with_fcz, load_run, remove_components

    raw, _meta, _fs = load_run(run)
    raw33 = car_with_fcz(raw)
    chs = list(raw33.ch_names)
    X = raw33.copy().filter(band[0], band[1], verbose="error").get_data()
    ica = mne.preprocessing.read_ica(paths.derived("preproc", "ica", f"{run}-ica.fif"), verbose="error")
    lab = json.loads(paths.derived("preproc", "ica", f"{run}-iclabel.json").read_text(encoding="utf-8"))
    S, W = backprojection(ica, X)
    Xc = remove_components(X, S, W, [int(k) for k in lab["excluded"]["R1"]])
    X100 = resample_poly(Xc, 2, 5, axis=1)
    X100 = (X100 - X100.mean(axis=1, keepdims=True)) / X100.std(axis=1, keepdims=True)
    return X100, chs


def trial_eeg(run: str, trials: list[dict], phase: str) -> tuple[np.ndarray, list[dict], list[str]]:
    """EEG of the trials of one run from the marker of the first segment (``trials``: start in native samples)."""
    data, chs = clean_100hz(run)
    n = int(TRIAL_S[phase] * FS_ENV)
    meta = [dict(t, start=int(t["start"]) // 10) for t in trials]  # native 1000 Hz -> 100 Hz
    meta = [m for m in meta if m["start"] + n <= data.shape[1]]
    X = np.stack([data[:, m["start"] : m["start"] + n].T for m in meta]).astype(np.float32) if meta else \
        np.zeros((0, n, len(chs)), np.float32)
    return X, meta, chs


def forward_phase(d: pd.DataFrame, eeg: list[np.ndarray], chs: list[str], envs: dict, phase: str) -> tuple[pd.DataFrame, dict]:
    """Forward TRF of every participant of a phase, with the stimulus-swap null; per-participant table and summary."""
    fs = FS_ENV
    lags = np.arange(int(round(LAGS_MS[0] * fs / 1000)), int(round(LAGS_MS[1] * fs / 1000)) + 1)
    fc = [chs.index(c) for c in FRONTOCENTRAL]
    n = int(TRIAL_S[phase] * fs)
    pre = ("env", "onset") if phase == "calibration" else ("env_mean", "onset_mean")
    keys = {s: (f"{pre[0]}|{s}", f"{pre[1]}|{s}") for s in d.stimulus.unique()}
    scale = (float(np.std(np.concatenate([envs[k[0]] for k in keys.values()]))),
             float(np.std(np.concatenate([envs[k[1]] for k in keys.values()]))))
    rows_out, kernels = [], []
    for si, sub in enumerate(sorted(d.subject.unique())):
        k = np.flatnonzero(d.subject == sub)
        ds = d.iloc[k].reset_index(drop=True)
        stim_names = sorted(ds.stimulus.unique())
        stims = [stimulus_array(envs, *keys[s], n, scale) for s in stim_names]
        sot = np.array([stim_names.index(s) for s in ds.stimulus])
        eegs = [eeg[i] for i in k]
        groups = ds.group.to_numpy()
        rng = np.random.default_rng(SEED + 31 * si + (0 if phase == "calibration" else 7))
        maps = np.vstack([np.arange(len(ds))] + [rng.permutation(len(ds)) for _ in range(N_PERM[phase])])
        rec = {"phase": phase, "subject": sub, "n_trials": len(ds), "n_stimuli": len(stim_names)}
        for wname, w in WINDOWS.items():
            rows = np.arange(int(w[phase][0] * fs), int(w[phase][1] * fs))
            res = forward_trf_cv(stims, eegs, sot, groups, lags, rows, LAMBDAS_FORWARD, N_OUTER, N_INNER, SEED + si,
                                 mappings=maps)
            rfc = res["r"][:, fc].mean(axis=1)
            null = rfc[1:]
            rec.update({f"r_fc_{wname}": float(rfc[0]), f"null_mean_{wname}": float(null.mean()),
                        f"p_perm_{wname}": float((np.sum(null >= rfc[0]) + 1) / (len(null) + 1))})
        rows_p = np.arange(int(WINDOWS["primary"][phase][0] * fs), int(WINDOWS["primary"][phase][1] * fs))
        Wk = fit_forward(stims, eegs, sot, groups, lags, rows_p, LAMBDAS_FORWARD, N_INNER, SEED + si)
        kern = Wk.reshape(len(lags), 2, -1)  # (lag, regressor, channel)
        kernels.append(kern)
        env_fc = kern[:, 0, fc].mean(axis=1)
        win = (lags * 1000 / fs >= 0) & (lags * 1000 / fs <= 500)
        rec["n1_latency_ms"] = float(lags[np.flatnonzero(win)[np.argmin(env_fc[win])]] * 1000 / fs)
        rows_out.append(rec)
    r = pd.DataFrame(rows_out)
    mean_k = np.stack(kernels).mean(axis=0)
    env_fc = mean_k[:, 0, fc].mean(axis=1)
    lag_ms = lags * 1000 / fs
    win = (lag_ms >= 0) & (lag_ms <= 500)
    j_n1 = np.flatnonzero(win)[np.argmin(env_fc[win])]
    summary = {"latency_ms": float(np.clip(lag_ms[j_n1] - LATENCY_CANONICAL_MS, *LATENCY_CLIP_MS))}
    for wname in WINDOWS:
        dlt = r[f"r_fc_{wname}"] - r[f"null_mean_{wname}"]
        summary[wname] = {"r_fc_median": float(r[f"r_fc_{wname}"].median()), "delta_median": float(dlt.median()),
                          "n_delta_gt0": int((dlt > 0).sum()), "n_subjects": len(r),
                          "wilcoxon_p": float(stats.wilcoxon(dlt, alternative="greater").pvalue),
                          "n_subjects_p_perm_lt_0.05": int((r[f"p_perm_{wname}"] < 0.05).sum())}
    return r, summary


def identify_calibration(d: pd.DataFrame, eeg: list[np.ndarray], envs: dict, latency_ms: float) -> tuple[pd.DataFrame, dict]:
    """Identification of the calibration WAV among the true one and two decoys of the same category."""
    bc = BACKWARD
    fs_in = FS_ENV
    dec = int(fs_in // bc["decimate_to_hz"])
    fs = fs_in / dec
    lags = np.arange(0, int(round(bc["lags_ms"][1] * fs / 1000)) + 1)
    rng = np.random.default_rng(SEED)
    n100 = int(TRIAL_S["calibration"] * fs_in)
    w = WINDOWS["primary"]["calibration"]
    rows = np.arange(int(w[0] * fs), int(w[1] * fs))
    wav_all = sorted(k.split("|")[1] for k in envs if k.startswith("env|") and "-" not in k)
    by_cat: dict[str, list[str]] = {}
    for wv in wav_all:
        by_cat.setdefault(category(wv), []).append(wv)

    def env_at(wav_key: str) -> np.ndarray:
        e = band_env(envs[wav_key].astype(float), fs_in, list(bc["envelope_band"]))
        return shifted(e, int(round(latency_ms * fs_in / 1000)), n100)[::dec]

    cand = {wv: env_at(f"env|{wv}")[rows] for wv in wav_all}
    id_rows, subj_rows = [], []
    for si, sub in enumerate(sorted(d.subject.unique())):
        k = np.flatnonzero(d.subject == sub)
        ds = d.iloc[k].reset_index(drop=True)
        Z = [backward_features(eeg[i][::dec], lags)[rows] for i in k]
        y = [cand[s] for s in ds.stimulus]
        rec, _ = backward_cv(Z, y, ds.stimulus.to_numpy(), bc["lambdas"], N_OUTER, N_INNER, SEED + si)
        for t, row in ds.iterrows():
            others = [wv for wv in by_cat[category(row.stimulus)] if wv != row.stimulus]
            r_true = corr(rec[t], cand[row.stimulus])
            hits, hit0 = [], 0
            for dr in range(bc["n_draws"]):
                dcy = rng.choice(others, bc["n_decoys"], replace=False)
                rs = np.array([r_true] + [corr(rec[t], cand[x]) for x in dcy])
                hits.append(int(np.argmax(rs) == 0))
                if dr == bc["binomial_draw"]:
                    hit0 = hits[-1]
            id_rows.append({"subject": sub, "trial_id": row.trial_id, "stimulus": row.stimulus, "r_recon": r_true,
                            "acc_draws": float(np.mean(hits)), "hit_draw0": hit0})
        x = pd.DataFrame([r for r in id_rows if r["subject"] == sub])
        subj_rows.append({"subject": sub, "n_trials": len(x), "r_recon_median": float(x.r_recon.median()),
                          "accuracy": float(x.acc_draws.mean()),
                          "binom_p": float(stats.binomtest(int(x.hit_draw0.sum()), len(x), bc["chance"],
                                                           alternative="greater").pvalue)})
    idt, sj = pd.DataFrame(id_rows), pd.DataFrame(subj_rows)
    n_hit, n_tot = int(idt.hit_draw0.sum()), len(idt)
    summary = {"latency_ms": latency_ms, "n_trials": n_tot, "mean_accuracy": float(sj.accuracy.mean()),
               "binomial_draw0": {"hits": n_hit, "n": n_tot,
                                  "p": float(stats.binomtest(n_hit, n_tot, bc["chance"], alternative="greater").pvalue)},
               "wilcoxon_acc_minus_chance_p": float(stats.wilcoxon(sj.accuracy - bc["chance"], alternative="greater").pvalue),
               "n_subjects_binom_p_lt_0.05": int((sj.binom_p < 0.05).sum())}
    return sj, summary
