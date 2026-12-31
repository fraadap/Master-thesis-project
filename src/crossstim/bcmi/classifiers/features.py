"""EEG features of the classifiers on the fixed window [2, 20] s of every segment (no labels involved).

- per-window series on 9 regions of interest (frontal midline, left and right frontal, central, centro-parietal,
  parietal, occipital, left and right temporal) from the saved band powers: differential entropy of 4 bands (34
  region-band pairs once high beta is excluded on the two temporal regions), differential asymmetries and band ratios;
- ``sr``: per segment, 10 statistics of the 34 differential-entropy series over the 33 windows (2 s, steps of 0.5 s)
  of [2, 20] s (340 columns); ``CW@L2`` uses only their means;
- ``pw``: per window, 17 windows (2 s, steps of 1 s, starts 2-18 s) x 115 features: differential entropy,
  asymmetries and band ratios from the band powers, Hjorth parameters, spectral and permutation entropy from the
  signal rebuilt with the saved ICA and the chosen rule.
"""

from __future__ import annotations

import json

import numpy as np
import pywt
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

from crossstim.bcmi import paths

ROI = {"FM": ["Fz", "FCz", "FC1", "FC2"], "FL": ["F3", "F7", "FC5"], "FR": ["F4", "F8", "FC6"], "C": ["C3", "Cz", "C4"],
       "CP": ["CP1", "CP2", "CP5", "CP6"], "P": ["P3", "Pz", "P4", "P7", "P8"], "O": ["O1", "O2"], "TL": ["T7", "FT9", "TP9"],
       "TR": ["T8", "FT10", "TP10"]}
PERIPHERAL_ROI = {"TL", "TR"}
BANDS4 = ("theta", "alpha", "beta_low", "beta_high")
ASYM = {"FPol": [("FP1", "FP2")], "Front": [("F3", "F4"), ("F7", "F8"), ("FC5", "FC6"), ("FC1", "FC2")],
        "Temp": [("FT9", "FT10"), ("T7", "T8"), ("TP9", "TP10")], "Cent": [("C3", "C4"), ("CP5", "CP6"), ("CP1", "CP2")],
        "PO": [("P3", "P4"), ("P7", "P8"), ("O1", "O2")]}
ASYM_NO_BH = {"FPol", "Temp"}
DCAU = {"left": [("FP1", "O1"), ("F3", "P3"), ("F7", "P7"), ("FC5", "CP5"), ("FC1", "CP1")], "mid": [("Fz", "Pz")],
        "right": [("FP2", "O2"), ("F4", "P4"), ("F8", "P8"), ("FC6", "CP6"), ("FC2", "CP2")]}
BH_EXCLUDED = {"T7", "T8", "FT9", "FT10", "TP9", "TP10", "FP1", "FPz", "FP2"}
STATS = ["mean", "median", "p10", "p90", "min", "max", "sd", "iqr", "range", "skew", "kurt", "slope", "half_diff", "d1", "d2",
         "d1_norm", "d2_norm", "n_peaks", "n_valleys", "peak_amp", "t_max", "ac1", "haar_1_2s", "haar_2_4s", "haar_4_8s"]
STAT_GROUP = {"mean": "level", "median": "level", "p10": "level", "p90": "level", "min": "level", "max": "level", "sd": "variability",
              "iqr": "variability", "range": "variability", "skew": "shape", "kurt": "shape", "slope": "trend", "half_diff": "trend",
              "d1": "picard", "d2": "picard", "d1_norm": "picard", "d2_norm": "picard", "n_peaks": "peaks", "n_valleys": "peaks",
              "peak_amp": "peaks", "t_max": "peaks", "ac1": "autocorr", "haar_1_2s": "haar", "haar_2_4s": "haar", "haar_4_8s": "haar"}
STEP_S = 0.5


def window_series(
    P: np.ndarray, ci: dict[str, int], bi: dict[str, int]
) -> tuple[np.ndarray, list[str], list[str]]:
    """``P``: (n_win, n_ch, n_bands) mean PSD in each band. Returns (n_win, n_feat), names and family (F1/F2/F3)."""
    lnP = np.log(P)
    cols, names, fam = [], [], []

    def roi_ln(chs: list[str], band: str) -> np.ndarray:
        return np.log(P[:, [ci[c] for c in chs], bi[band]].mean(axis=1))

    for r, chs in ROI.items():
        tot = roi_ln(chs, "total")
        for b in BANDS4:
            if b == "beta_high" and r in PERIPHERAL_ROI:
                continue
            de = roi_ln(chs, b)
            cols += [de, de - tot]
            names += [f"DE_{r}_{b}", f"REL_{r}_{b}"]
            fam += ["F1", "F1"]
    for g, pairs in ASYM.items():
        for b in BANDS4:
            if b == "beta_high" and g in ASYM_NO_BH:
                continue
            L = np.stack([lnP[:, ci[a], bi[b]] for a, _ in pairs], 1)
            R = np.stack([lnP[:, ci[c], bi[b]] for _, c in pairs], 1)
            cols += [(L - R).mean(1), (np.log(np.abs(L)) - np.log(np.abs(R))).mean(1)]
            names += [f"DASM_{g}_{b}", f"RASM_{g}_{b}"]
            fam += ["F2", "F2"]
    for g, pairs in DCAU.items():
        for b in BANDS4:
            pp = [
                (f, q)
                for f, q in pairs
                if not (b == "beta_high" and (f in BH_EXCLUDED or q in BH_EXCLUDED))
            ]
            if not pp:
                continue
            cols.append(
                np.stack(
                    [lnP[:, ci[f], bi[b]] - lnP[:, ci[q], bi[b]] for f, q in pp], 1
                ).mean(1)
            )
            names.append(f"DCAU_{g}_{b}")
            fam.append("F2")
    for r, chs in ROI.items():
        idx = [ci[c] for c in chs]
        pt, pa = P[:, idx, bi["theta"]].mean(1), P[:, idx, bi["alpha"]].mean(1)
        pb = P[:, idx, bi["beta_low"]].mean(1) + (
            0.0 if r in PERIPHERAL_ROI else P[:, idx, bi["beta_high"]].mean(1)
        )
        cols += [
            np.log(pt) - np.log(pb),
            np.log(pt + pa) - np.log(pb),
            np.log(pb) - np.log(pa + pt),
        ]
        names += [f"TB_{r}", f"TAB_{r}", f"ENG_{r}"]
        fam += ["F3", "F3", "F3"]
    return np.column_stack(cols), names, fam


def haar_energy(x: np.ndarray, level: int) -> float:
    if len(x) < 2**level:
        return np.nan
    c = pywt.wavedec(x - x.mean(), "haar", level=level)
    return float(np.mean(c[1] ** 2))  # c[1] = detail at the coarsest requested level


def a_stats(x: np.ndarray) -> list[float]:
    """The 25 statistics of :data:`STATS` on a per-window series (steps of 0.5 s)."""
    n = len(x)
    nan = np.nan
    if n == 0:
        return [nan] * len(STATS)
    sd = float(np.std(x, ddof=1)) if n > 1 else nan
    t = np.arange(n) * STEP_S
    d1 = np.abs(np.diff(x)).mean() if n > 1 else nan
    d2 = np.abs(x[2:] - x[:-2]).mean() if n > 2 else nan
    if n >= 3 and np.isfinite(sd) and sd > 0:
        pk, pr = find_peaks(x, prominence=sd)
        vl, _ = find_peaks(-x, prominence=sd)
        n_pk, n_vl = float(len(pk)), float(len(vl))
        amp = float(pr["prominences"].mean()) if len(pk) else 0.0
        ac1 = (
            float(np.corrcoef(x[:-1], x[1:])[0, 1])
            if np.std(x[:-1]) > 0 and np.std(x[1:]) > 0
            else nan
        )
    else:
        n_pk = n_vl = amp = ac1 = nan
    h = n // 2
    return [float(x.mean()), float(np.median(x)), float(np.percentile(x, 10)), float(np.percentile(x, 90)), float(x.min()), float(x.max()),
            sd, float(np.subtract(*np.percentile(x, [75, 25]))) if n > 1 else nan, float(x.max() - x.min()),
            float(skew(x)) if n > 2 and sd > 0 else nan, float(kurtosis(x)) if n > 3 and sd > 0 else nan,
            float(np.polyfit(t, x, 1)[0]) if n > 1 else nan, float(x[h:].mean() - x[:h].mean()) if n > 1 else nan,
            float(d1), float(d2), float(d1 / sd) if n > 1 and sd > 0 else nan, float(d2 / sd) if n > 2 and sd > 0 else nan,
            n_pk, n_vl, amp, float(np.argmax(x) / (n - 1)) if n > 1 else nan, ac1,
            haar_energy(x, 2), haar_energy(x, 3), haar_energy(x, 4)]


GRID = np.arange(0.0, 18.0 + 1e-9, 0.5)  # window starts of the saved band powers (2 s windows)
FIX_SR = GRID >= 2.0  # 33 windows in [2, 20]
FIX_PW = (GRID >= 2.0) & (np.abs(GRID - np.round(GRID)) < 1e-9)  # 17 windows, starts 2, 3, ..., 18
SR_STATS = ["mean", "sd", "slope", "p10", "p90", "peak_rate", "ac1", "haar_1_2s", "haar_2_4s", "haar_4_8s"]
FS = 250.0


def de_names() -> list[str]:
    return [f"DE_{r}_{b}" for r in ROI for b in BANDS4 if not (b == "beta_high" and r in PERIPHERAL_ROI)]


def sr_stats(x: np.ndarray) -> list[float]:
    """The 10 statistics of the ``SR`` scheme on a per-window series (steps of 0.5 s); peaks as a rate per minute."""
    x = x[np.isfinite(x)]
    s = dict(zip(["mean", "median", "p10", "p90", "min", "max", "sd", "iqr", "range", "skew", "kurt", "slope", "half_diff", "d1", "d2",
                  "d1_norm", "d2_norm", "n_peaks", "n_valleys", "peak_amp", "t_max", "ac1", "haar_1_2s", "haar_2_4s", "haar_4_8s"],
                 a_stats(x), strict=True))
    dur_min = ((len(x) - 1) * 0.5 + 2.0) / 60.0 if len(x) else np.nan
    s["peak_rate"] = s["n_peaks"] / dur_min if np.isfinite(s["n_peaks"]) else np.nan
    return [s[k] for k in SR_STATS]


def pw_columns() -> tuple[list[str], list[str]]:
    """Names of the columns from the band powers (DE, DASM, ratios) and from the signal (Hjorth, entropies)."""
    bp_cols = de_names()
    bp_cols += [f"DASM_{g}_{b}" for g in ASYM for b in BANDS4 if not (b == "beta_high" and g in ASYM_NO_BH)]
    bp_cols += [f"{p}_{r}" for r in ROI for p in ("TB", "TAB", "ENG")]
    sig_cols = [f"{p}_{r}" for r in ROI for p in ("HJMOB", "HJCOM", "SPEN", "PEN")]
    return bp_cols, sig_cols


def hjorth(x: np.ndarray) -> tuple[float, float]:
    dx, ddx = np.diff(x), np.diff(x, 2)
    vx, vdx, vddx = x.var(), dx.var(), ddx.var()
    mob = np.sqrt(vdx / vx) if vx > 0 else np.nan
    com = (np.sqrt(vddx / vdx) / mob) if vdx > 0 and np.isfinite(mob) and mob > 0 else np.nan
    return float(mob), float(com)


def spectral_entropy(x: np.ndarray) -> float:
    """Normalized Shannon entropy of the PSD (Hann, whole window) between 1 and 45 Hz."""
    from scipy import signal

    n = len(x)
    w = signal.get_window("hann", n)
    P = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / FS)
    band = (f >= 1.0) & (f <= 45.0)
    p = P[band] / P[band].sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(band.sum()))


def sr_run(run: str) -> tuple[list[str], np.ndarray]:
    """``SR`` features of the segments of one run."""
    z = np.load(paths.derived("preproc", "feat", f"{run}.npz"), allow_pickle=False)
    chs = [str(c) for c in z["channels"]]
    ci = {c: i for i, c in enumerate(chs)}
    bi = {str(b): i for i, b in enumerate(z["bands"])}
    assert np.allclose(z["win_starts"], GRID)
    segs = json.loads(str(z["segments"]))
    bp = z["bp_R1"].astype(np.float64)
    keep = de_names()
    rows, ids = [], []
    for k, s in enumerate(segs):
        S, names, _ = window_series(bp[k], ci, bi)
        S = S[FIX_SR][:, [names.index(n) for n in keep]]
        rows.append(np.concatenate([sr_stats(S[:, j]) for j in range(S.shape[1])]))
        ids.append(s["segment_id"])
    return ids, np.vstack(rows).astype(np.float32)


def pw_run(run: str) -> list[dict]:
    """``PW`` features of the windows of the segments of one run."""
    import antropy
    import mne

    from crossstim.bcmi.data.cache import load_segments
    from crossstim.bcmi.preprocessing import BANDS as BP_BANDS
    from crossstim.bcmi.preprocessing import backprojection, car_with_fcz, load_run, remove_components, spans250

    z = np.load(paths.derived("preproc", "feat", f"{run}.npz"), allow_pickle=False)
    chs = [str(c) for c in z["channels"]]
    ci = {c: i for i, c in enumerate(chs)}
    bi = {str(b): i for i, b in enumerate(z["bands"])}
    segs = json.loads(str(z["segments"]))
    bp = z["bp_R1"].astype(np.float64)
    raw, _meta, fs_native = load_run(run)
    raw33 = car_with_fcz(raw)
    assert raw33.ch_names == chs, run
    X45 = raw33.copy().filter(1.0, 45.0, verbose="error").get_data()
    ica = mne.preprocessing.read_ica(paths.derived("preproc", "ica", f"{run}-ica.fif"), verbose="error")
    excl = json.loads(paths.derived("preproc", "ica", f"{run}-iclabel.json").read_text(encoding="utf-8"))["excluded"]["R1"]
    S45, W45 = backprojection(ica, X45)
    Xc = remove_components(X45, S45, W45, excl)
    spans = spans250(load_segments(run), fs_native)
    bp_cols, sig_cols = pw_columns()
    starts = GRID[FIX_PW]
    out_rows = []
    assert list(BP_BANDS)[:4] == list(BANDS4)
    for k, s in enumerate(segs):
        a = spans[k][0]
        Sb, names, _ = window_series(bp[k][FIX_PW], ci, bi)
        Sb = Sb[:, [names.index(n) for n in bp_cols]]
        for j, w0 in enumerate(starts):
            i0 = a + int(round(w0 * FS))
            seg = Xc[:, i0 : i0 + int(round(2.0 * FS))]
            vals = []
            for rch in ROI.values():
                x = seg[[ci[c] for c in rch]].mean(axis=0)
                x = x - x.mean()
                mob, com = hjorth(x)
                vals += [mob, com, spectral_entropy(x), float(antropy.perm_entropy(x, order=4, delay=1, normalize=True))]
            out_rows.append({"segment_id": s["segment_id"], "w": float(w0), **dict(zip(bp_cols, Sb[j], strict=True)),
                             **dict(zip(sig_cols, vals, strict=True))})
    return out_rows
