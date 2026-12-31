"""EEG preprocessing of the affective BCMI recordings (final pipeline).

For every run of the calibration and training sessions:

- the 32 EEG channels are read from the EDF (physical values, end padding trimmed), resampled from 1000 to 250 Hz
  with a polyphase filter and notch-filtered at 50 and 100 Hz;
- the reference electrode FCz is added back as a channel of zeros and all 33 channels are referenced to their
  common average (rank 32);
- an extended Picard ICA (non-orthogonal, 32 components) is fitted on a copy filtered between 1 and 100 Hz, and the
  components are classified with ICLabel;
- three candidate rules select the components to remove (:func:`rule_exclusions`), and quality metrics are computed
  on the samples inside the segments: (a) residual ocular activity, (b) residual high-frequency (muscle) power,
  (c) brain variance kept, (d) number of removed components;
- band powers are computed on windows of 2 s with steps of 0.5 s over the first 20 s of every segment, on the
  1-45 Hz branch, for each rule and without ICA.

The rule is then chosen with :func:`choose`. The variant ``c27`` drops the five most frontal channels (FP1, FPz, FP2,
F7, F8), keeps 27 channels plus FCz (common average over 28), fits an ICA with 27 components and applies only the
chosen rule.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import resample_poly

from crossstim.bcmi import paths
from crossstim.bcmi.data.bids import EdfHeader, physical, read_digital, read_edf_header, trailing_padding_s
from crossstim.bcmi.data.cache import load_meta, load_segments, raw100_dir

# Column order of the probability matrix of mne-icalabel (documented in iclabel_label_components).
ICLABEL_CLASSES = ["brain", "muscle artifact", "eye blink", "heart beat", "line noise", "channel noise", "other"]
BRAIN, MUSCLE, EYE, HEART, LINE, CHANNEL, OTHER = range(7)
ARTEFACT_CLASSES = (MUSCLE, EYE, HEART, LINE, CHANNEL)

# Bands as half-open intervals [lo, hi) in Hz. The first four are the affective bands; gamma and emg are proxies of
# muscle activity only; delta feeds the ocular control; total is the denominator of relative power.
BANDS: dict[str, tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta_low": (13.0, 20.0),
    "beta_high": (20.0, 30.0),
    "gamma": (30.0, 45.0),
    "emg": (20.0, 45.0),
    "delta": (1.0, 4.0),
    "total": (1.0, 30.0),
}
FS = 250.0
SEG_S = 20.0  # EEG span analyzed in every segment (music time 0-20 s)
WIN_STARTS = np.arange(0.0, SEG_S - 2.0 + 1e-9, 0.5)  # 37 windows of 2 s
FRONTAL5 = ["FP1", "FPz", "FP2", "F7", "F8"]
TEMPORAL6 = ["T7", "T8", "FT9", "FT10", "TP9", "TP10"]
VERSIONS = ("R0", "R1", "R2", "noica")
ICA_SEED = 0
CHOICE_SEED = 26011


def rule_exclusions(probs: np.ndarray) -> dict[str, list[int]]:
    """Components removed by the rules R0, R1 and R2 (``probs``: ``(n_comp, 7)`` in ICLabel order).

    R0 removes a component whose most probable class is an artifact with probability at least 0.80. R1 removes a
    component whose probability of being ocular is at least 0.60 or muscular at least 0.65, in both cases with a
    probability of being brain below 0.25, or whose probability of being cardiac, line noise or channel noise is at
    least 0.70. R2 adds to R0 the components most probably ocular with probability at least 0.50.
    """
    best = probs.argmax(axis=1)
    pbest = probs[np.arange(len(probs)), best]
    r0 = [
        k for k in range(len(probs)) if best[k] in ARTEFACT_CLASSES and pbest[k] >= 0.80
    ]
    r1 = [
        k
        for k in range(len(probs))
        if (
            (probs[k, EYE] >= 0.60 or probs[k, MUSCLE] >= 0.65)
            and probs[k, BRAIN] < 0.25
        )
        or max(probs[k, HEART], probs[k, LINE], probs[k, CHANNEL]) >= 0.70
    ]
    r2 = sorted(
        set(r0) | {k for k in range(len(probs)) if best[k] == EYE and pbest[k] >= 0.50}
    )
    return {"R0": r0, "R1": r1, "R2": r2}


def backprojection(
    ica, data: np.ndarray, picks: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Sources ``S`` (n_comp, n) and topographies in channel units ``W`` (n_ch, n_comp).

    The contribution of component k to the data is ``W[:, k:k+1] @ S[k:k+1]``, the same linear reconstruction as
    ``ICA.apply``.
    """
    n = ica.n_components_
    pw = np.asarray(ica.pre_whitener_, float).reshape(-1, 1)
    x = data / pw
    if ica.pca_mean_ is not None:
        x = x - ica.pca_mean_[:, None]
    S = ica.unmixing_matrix_ @ (ica.pca_components_[:n] @ x)
    W = pw * (ica.pca_components_[:n].T @ ica.mixing_matrix_)
    return S, W


def remove_components(
    data: np.ndarray, S: np.ndarray, W: np.ndarray, exclude: list[int]
) -> np.ndarray:
    """Data without the components ``exclude`` (identical to ``ICA.apply(exclude=...)`` with all PCA components)."""
    if not exclude:
        return data.copy()
    ex = np.asarray(exclude, int)
    return data - W[:, ex] @ S[ex]


def component_variance(S: np.ndarray, W: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Back-projected variance of every component, summed over channels, on the samples ``mask``."""
    return (W**2).sum(axis=0) * S[:, mask].var(axis=1)


def brain_variance_kept(
    probs: np.ndarray, v: np.ndarray, exclude: list[int]
) -> tuple[float, float]:
    """Metric (c): brain variance kept, weighted by the brain probability and literal (brain probability >= 0.5)."""
    keep = np.ones(len(v), bool)
    keep[np.asarray(exclude, int)] = False
    pb = probs[:, BRAIN]
    weighted = float((pb * v)[keep].sum() / (pb * v).sum())
    lit = pb >= 0.5
    literal = float(v[lit & keep].sum() / v[lit].sum()) if lit.any() else float("nan")
    return weighted, literal


def bandpass(
    x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter along the last axis."""
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def mean_abs_corr(chans: np.ndarray, ref: np.ndarray) -> float:
    """Mean absolute correlation between every row of ``chans`` and ``ref``."""
    c = chans - chans.mean(axis=1, keepdims=True)
    r = ref - ref.mean()
    num = c @ r
    den = np.sqrt((c**2).sum(axis=1) * (r**2).sum())
    return float(np.mean(np.abs(num / den)))


def blink_p2p(
    x: np.ndarray, peaks: np.ndarray, fs: float, half_s: float = 0.5
) -> float:
    """Peak-to-peak amplitude of the average of ``x`` around the blinks (``+-half_s``)."""
    h = int(round(half_s * fs))
    ok = peaks[(peaks - h >= 0) & (peaks + h < x.size)]
    if ok.size == 0:
        return float("nan")
    ep = np.stack([x[p - h : p + h + 1] for p in ok])
    m = ep.mean(axis=0)
    return float(m.max() - m.min())


def welch_psd(
    data: np.ndarray, fs: float, spans: list[tuple[int, int]], win_s: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD (Hann of 2 s, 50% overlap) averaged over the spans ``(start, stop)``: ``(freqs, (n_ch, n_freq))``."""
    nper = int(round(win_s * fs))
    acc, n = None, 0
    for a, b in spans:
        if b - a < nper:
            continue
        f, P = signal.welch(
            data[:, a:b],
            fs=fs,
            window="hann",
            nperseg=nper,
            noverlap=nper // 2,
            axis=-1,
        )
        acc = P if acc is None else acc + P
        n += 1
    if acc is None:
        raise ValueError("no span long enough for Welch")
    return f, acc / n


def band_mask(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Frequencies in the half-open band ``[lo, hi)``."""
    return (freqs >= lo) & (freqs < hi)


def window_bandpower(
    data: np.ndarray,
    fs: float,
    start: int,
    starts_s: np.ndarray,
    bands: dict[str, tuple[float, float]],
    win_s: float = 2.0,
) -> np.ndarray:
    """Mean PSD in each band for Hann windows of ``win_s`` starting at ``start + starts_s * fs``.

    Returns ``(n_win, n_ch, n_bands)`` in squared units per Hz (linear scale): the mean over the windows of a longer span is
    the Welch estimate on that span, and its natural logarithm is the log band power.
    """
    nper = int(round(win_s * fs))
    win = signal.get_window("hann", nper)
    scale = 1.0 / (fs * (win**2).sum())
    idx = start + np.rint(np.asarray(starts_s) * fs).astype(int)
    seg = np.stack([data[:, i : i + nper] for i in idx])  # (n_win, n_ch, nper)
    seg = signal.detrend(seg, axis=-1, type="constant")
    F = np.fft.rfft(seg * win, axis=-1)
    P = (np.abs(F) ** 2) * scale
    P[..., 1:-1] *= 2.0  # one-sided (nper even: Nyquist bin not doubled)
    freqs = np.fft.rfftfreq(nper, 1.0 / fs)
    out = np.empty((len(idx), data.shape[0], len(bands)), np.float64)
    for b, (lo, hi) in enumerate(bands.values()):
        out[..., b] = P[..., band_mask(freqs, lo, hi)].mean(axis=-1)
    return out


def load_eeg(
    hdr: EdfHeader,
    dig: np.ndarray,
    n_eff: int,
    channels: list[str],
    sfreq_out: float,
    montage: str,
) -> mne.io.RawArray:
    """EEG channels (V) resampled to ``sfreq_out`` one channel at a time, which keeps the memory low."""
    fs = hdr.sfreqs[hdr.labels.index(channels[0])]
    ratio = Fraction(sfreq_out / fs).limit_denominator(1000)
    rows = [
        resample_poly(
            physical(hdr, dig, ch)[:n_eff] * 1e-6, ratio.numerator, ratio.denominator
        )
        for ch in channels
    ]
    info = mne.create_info(channels, sfreq_out, "eeg")
    raw = mne.io.RawArray(np.vstack(rows), info, verbose="error")
    raw.set_montage(
        mne.channels.make_standard_montage(montage), match_case=False, verbose="error"
    )
    return raw


def iclabel_probs(
    raw_ica: mne.io.BaseRaw, ica: mne.preprocessing.ICA, backend: str
) -> np.ndarray:
    """ICLabel probabilities ``(n_components, 7)`` in the order of ``ICLABEL_CLASSES``."""
    from mne_icalabel.iclabel import iclabel_label_components

    probs = np.asarray(
        iclabel_label_components(raw_ica, ica, inplace=False, backend=backend)
    )
    if probs.shape != (ica.n_components_, len(ICLABEL_CLASSES)):
        raise ValueError(f"unexpected ICLabel output shape {probs.shape}")
    return probs


def detect_blinks(
    x: np.ndarray,
    fs: float,
    band: list[float],
    threshold_mad: float,
    min_separation_s: float,
) -> np.ndarray:
    """Indices of the blink peaks.

    The signal is filtered in ``band`` (zero-phase Butterworth of order 2); the threshold is the median plus
    ``threshold_mad * 1.4826 * MAD``, with a minimum distance of ``min_separation_s`` between peaks.
    """
    b, a = signal.butter(2, band, btype="band", fs=fs)
    xf = signal.filtfilt(b, a, np.asarray(x, float))
    med = np.median(xf)
    mad = np.median(np.abs(xf - med))
    peaks, _ = signal.find_peaks(
        xf,
        height=med + threshold_mad * 1.4826 * mad,
        distance=max(int(min_separation_s * fs), 1),
    )
    return peaks


def blink_free_mask(
    n: int, peaks: np.ndarray, fs: float, exclude_s: float
) -> np.ndarray:
    """True on the samples farther than ``exclude_s`` from every blink."""
    m = np.ones(n, bool)
    w = int(round(exclude_s * fs))
    for p in peaks:
        m[max(p - w, 0) : p + w + 1] = False
    return m


def slow_eog(
    eeg: np.ndarray,
    ch_names: list[str],
    up: list[str],
    down: list[str],
    fs: float,
    lowpass_hz: float,
) -> np.ndarray:
    """Slow EOG: mean(``up``) - mean(``down``), zero-phase low-pass (Butterworth of order 4)."""
    ci = {c: i for i, c in enumerate(ch_names)}
    v = np.asarray(eeg, float)[:, [ci[c] for c in up]].mean(axis=1) - np.asarray(
        eeg, float
    )[:, [ci[c] for c in down]].mean(axis=1)
    b, a = signal.butter(4, lowpass_hz, btype="low", fs=fs)
    return signal.filtfilt(b, a, v)


def car_with_fcz(raw):
    """Add FCz (the recording reference) as a channel of zeros and re-reference to the common average."""
    import mne

    raw = mne.add_reference_channels(raw, "FCz", copy=True)
    raw.set_montage(
        mne.channels.make_standard_montage("standard_1005"),
        match_case=False,
        verbose="error",
    )
    raw.set_eeg_reference("average", projection=False, verbose="error")
    return raw


def fit_ica(ri, n_comp: int, seed: int):
    """Extended Picard ICA, non-orthogonal, with a fixed seed."""
    import mne

    ica = mne.preprocessing.ICA(
        n_components=n_comp,
        method="picard",
        fit_params={"extended": True, "ortho": False},
        max_iter="auto",
        random_state=seed,
        verbose="error",
    )
    ica.fit(ri, verbose="error")
    return ica


def spans250(segs: list[dict], fs_native: float) -> list[tuple[int, int]]:
    """Spans of the first 20 s of every segment, in samples at 250 Hz."""
    k = FS / fs_native
    return [
        (
            int(round(s["start"] * k)),
            int(round(s["start"] * k)) + int(round(SEG_S * FS)),
        )
        for s in segs
    ]


def quality(
    clean: np.ndarray,
    rawd: np.ndarray,
    chs: list[str],
    mask: np.ndarray,
    spans,
    heog,
    veog,
    peaks,
    probs,
    v,
    excl,
) -> dict:
    """Metrics (a)-(d) of a cleaned version against the uncleaned data (both filtered between 1 and 100 Hz)."""
    ci = {c: i for i, c in enumerate(chs)}
    fr = [ci[c] for c in FRONTAL5 if c in ci]
    cf = bandpass(clean[fr], FS, 1.0, 8.0)
    a_heog = mean_abs_corr(cf[:, mask], heog[mask])
    a_veog = mean_abs_corr(cf[:, mask], veog[mask])
    rf = bandpass(rawd[fr], FS, 1.0, 8.0)
    p2p_c = blink_p2p(cf.mean(axis=0), peaks, FS)
    p2p_r = blink_p2p(rf.mean(axis=0), peaks, FS)
    a_blink = p2p_c / p2p_r if np.isfinite(p2p_r) and p2p_r > 0 else float("nan")
    te = [ci[c] for c in TEMPORAL6]
    f, Pc = welch_psd(clean[te], FS, spans)
    _, Pr = welch_psd(rawd[te], FS, spans)
    m = band_mask(f, 20.0, 45.0)
    b = float(np.mean(np.log(Pc[:, m].mean(axis=1) / Pr[:, m].mean(axis=1))))
    if probs is not None:
        cw, cl = brain_variance_kept(probs, v, excl)
    else:
        cw, cl = 1.0, 1.0
    return {"a_heog": a_heog, "a_veog": a_veog, "a_blink": a_blink, "b_emg": b, "c_weighted": cw, "c_literal": cl,
            "d_removed": len(excl), "n_blinks": int(peaks.size)}


def load_run(run: str, drop: list[str] | None = None):
    """MNE raw at 250 Hz: EEG channels (minus ``drop``), notch filters at 50 and 100 Hz; reference still FCz."""
    meta = load_meta(raw100_dir() / run.split("_")[0] / f"{run}.npz")
    hdr = read_edf_header(Path(meta["edf"]))
    dig = read_digital(hdr)
    fs = hdr.sfreqs[0]
    n_eff = int(round((hdr.duration_s - trailing_padding_s(hdr, dig)) * fs))
    chs = [c for c in meta["eeg_channels"] if c not in (drop or [])]
    raw = load_eeg(hdr, dig, n_eff, chs, FS, "standard_1005")
    raw.notch_filter([50.0, 100.0], verbose="error")
    return raw, meta, fs


def process_run(run: str) -> dict:
    """Preprocess one run with the 33-channel montage and compute the quality metrics of the three rules."""
    segs = load_segments(run)
    raw, meta, fs_native = load_run(run)
    raw33 = car_with_fcz(raw)
    chs = raw33.ch_names
    assert len(chs) == 33 and chs[-1] == "FCz"
    ri = raw33.copy().filter(1.0, 100.0, verbose="error")
    rank = int(np.linalg.matrix_rank(ri.get_data()[:, : min(ri.n_times, 60000)], tol=None))
    ica = fit_ica(ri, 32, ICA_SEED)
    probs = iclabel_probs(ri, ica, "onnx")
    excl = rule_exclusions(probs)
    n = ri.n_times
    spans = [(a, min(b, n)) for a, b in spans250(segs, fs_native)]
    mask = np.zeros(n, bool)
    for a, b in spans:
        mask[a:b] = True
    X100 = ri.get_data()
    S100, W = backprojection(ica, X100)
    v = component_variance(S100, W, mask)
    ci = {c: i for i, c in enumerate(chs)}
    heog = bandpass(X100[ci["F8"]] - X100[ci["F7"]], FS, 1.0, 8.0)
    veog = bandpass(X100[[ci[c] for c in ("FP1", "FPz", "FP2")]].mean(axis=0)
                    - X100[[ci["O1"], ci["O2"]]].mean(axis=0), FS, 1.0, 8.0)
    peaks_all = detect_blinks(X100[[ci["FP1"], ci["FP2"]]].mean(axis=0), FS, [1.0, 10.0], 6.0, 2.0)
    peaks = peaks_all[mask[peaks_all]]
    rows = []
    for rule in ("R0", "R1", "R2"):
        clean = remove_components(X100, S100, W, excl[rule])
        rows.append({"run": run, "version": rule,
                     **quality(clean, X100, chs, mask, spans, heog, veog, peaks, probs, v, excl[rule])})
    rows.append({"run": run, "version": "noica",
                 **quality(X100, X100, chs, mask, spans, heog, veog, peaks, None, v, [])})
    # band powers on the feature branch (1-45 Hz)
    X45 = raw33.copy().filter(1.0, 45.0, verbose="error").get_data()
    S45, W45 = backprojection(ica, X45)
    feats = {}
    for ver in VERSIONS:
        Xc = X45 if ver == "noica" else remove_components(X45, S45, W45, excl[ver])
        feats[ver] = np.stack([window_bandpower(Xc, FS, a, WIN_STARTS, BANDS) for a, _ in spans]).astype(np.float32)
    out = paths.derived("preproc", "ica", f"{run}-ica.fif")
    ica.save(out, overwrite=True, verbose="error")
    lab = {"classes": ICLABEL_CLASSES, "probs": probs.tolist(), "excluded": excl, "var_backproj": v.tolist(),
           "n_iter": int(ica.n_iter_), "rank": rank, "channels": chs}
    out.with_name(f"{run}-iclabel.json").write_text(json.dumps(lab), encoding="utf-8")
    target = paths.derived("preproc", "feat", f"{run}.npz")
    tmp = target.with_name(f"{run}.tmp.npz")
    np.savez(tmp, **{f"bp_{k}": v_ for k, v_ in feats.items()}, win_starts=WIN_STARTS, bands=np.array(list(BANDS)),
             channels=np.array(chs), segments=json.dumps(segs))
    os.replace(tmp, target)
    for r in rows:
        r.update({"rank": rank, "n_iter": int(ica.n_iter_), "n_brain_ge05": int((probs[:, BRAIN] >= 0.5).sum())})
    return {"run": run, "rows": rows}


def process_c27(run: str, rule: str) -> dict:
    """Variant with 27 channels plus FCz and the chosen rule: band powers per window only."""
    segs = load_segments(run)
    raw, meta, fs_native = load_run(run, drop=FRONTAL5)
    r28 = car_with_fcz(raw)
    ri = r28.copy().filter(1.0, 100.0, verbose="error")
    ica = fit_ica(ri, 27, ICA_SEED)
    probs = iclabel_probs(ri, ica, "onnx")
    excl = rule_exclusions(probs)[rule]
    spans = spans250(segs, fs_native)
    X45 = r28.copy().filter(1.0, 45.0, verbose="error").get_data()
    S, W = backprojection(ica, X45)
    Xc = remove_components(X45, S, W, excl)
    bp = np.stack([window_bandpower(Xc, FS, a, WIN_STARTS, BANDS) for a, _ in spans]).astype(np.float32)
    ica.save(paths.derived("preproc", "ica_c27", f"{run}-ica.fif"), overwrite=True, verbose="error")
    target = paths.derived("preproc", "feat_c27", f"{run}.npz")
    tmp = target.with_name(f"{run}.tmp.npz")
    np.savez(tmp, bp=bp, win_starts=WIN_STARTS, bands=np.array(list(BANDS)), channels=np.array(r28.ch_names),
             segments=json.dumps(segs), probs=probs, excluded=np.array(excl, int))
    os.replace(tmp, target)
    return {"run": run, "n_removed": len(excl), "n_iter": int(ica.n_iter_)}


def choose(quality_runs: pd.DataFrame, seed: int = CHOICE_SEED, n_boot: int = 2000) -> dict:
    """Choose the ICLabel rule from the per-run quality metrics.

    The metrics (a) and (b) are z-scored over all pairs of rule and run, and the score of a run is z(a) + z(b),
    lower being cleaner. The rule with the lowest mean score wins, provided that its mean brain variance kept (c) is
    at least 0.90 of that of R0; it replaces R0 only if the 95% interval of its difference from R0, from a paired
    bootstrap over runs, excludes zero.
    """
    c = quality_runs[quality_runs.version.isin(["R0", "R1", "R2"])].copy()
    for col in ("a_heog", "a_veog", "a_blink"):
        c[f"z_{col}"] = (c[col] - c[col].mean()) / c[col].std(ddof=1)
    c["a"] = c[["z_a_heog", "z_a_veog", "z_a_blink"]].mean(axis=1)
    c["z_a"] = (c.a - c.a.mean()) / c.a.std(ddof=1)
    c["z_b"] = (c.b_emg - c.b_emg.mean()) / c.b_emg.std(ddof=1)
    c["score"] = c.z_a + c.z_b
    piv = c.pivot(index="run", columns="version", values="score").dropna()
    cmean = c.groupby("version").c_weighted.mean()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(piv), size=(n_boot, len(piv)))
    res = {}
    for rule in ("R0", "R1", "R2"):
        d = (piv[rule] - piv["R0"]).to_numpy()
        boot = d[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res[rule] = {"mean_score": float(piv[rule].mean()), "diff_vs_R0": float(d.mean()), "ci_lo": float(lo),
                     "ci_hi": float(hi), "c_weighted_mean": float(cmean[rule]),
                     "c_ratio_vs_R0": float(cmean[rule] / cmean["R0"]), "c_ok": bool(cmean[rule] >= 0.90 * cmean["R0"])}
    eligible = [r for r in ("R0", "R1", "R2") if res[r]["c_ok"]]
    best = min(eligible, key=lambda r: res[r]["mean_score"])
    chosen = best if best == "R0" or res[best]["ci_hi"] < 0 else "R0"
    return {"per_rule": res, "best_by_mean": best, "chosen": chosen, "n_runs": int(len(piv)), "n_boot": n_boot,
            "seed": seed}
