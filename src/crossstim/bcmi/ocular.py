"""Ocular measures from the 100 Hz cache (reference FCz, no ICA).

- HEOG = F7 - F8 and VEOG = mean(FP1, FP2) - mean(O1, O2), low-pass filtered at 1 Hz, averaged over a window;
- blinks in the window: peaks of mean(FP1, FP2) filtered between 1 and 10 Hz, threshold 6 MAD, at least 2 s apart,
  detected on the whole run;
- VEOG without blinks: VEOG on the samples farther than 0.5 s from every blink (missing when the whole window is
  close to a blink, or when a channel is flat);
- low-frequency power: log power between 1 and 4 Hz of FP1, FPz, FP2, F7 - F8 and FT9 - FT10 (Hann periodogram on
  the window) and the log of the mean absolute derivative of the two bipolar derivations.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import periodogram

from crossstim.bcmi.preprocessing import blink_free_mask, detect_blinks, slow_eog

OCULAR_FEATURES = ("heog", "veog", "n_blinks", "veog_blink_free", "lp14_FP1", "lp14_FPz", "lp14_FP2",
                   "lp14_F7-F8", "absd_F7-F8", "lp14_FT9-FT10", "absd_FT9-FT10")
BLINK = {"channels": ("FP1", "FP2"), "band": (1.0, 10.0), "threshold_mad": 6.0, "min_separation_s": 2.0,
         "exclude_s": 0.5}
VEOG_UP, VEOG_DOWN, EOG_LP_HZ = ("FP1", "FP2"), ("O1", "O2"), 1.0


def run_ocular(eeg: np.ndarray, chs: list[str], fs: float) -> dict[str, np.ndarray]:
    """Ocular series of a run; ``eeg`` of shape ``(samples, channels)``."""
    import mne

    e = np.asarray(eeg, float)
    ci = {c: i for i, c in enumerate(chs)}
    heog = e[:, ci["F7"]] - e[:, ci["F8"]]
    veog = e[:, [ci[c] for c in VEOG_UP]].mean(axis=1) - e[:, [ci[c] for c in VEOG_DOWN]].mean(axis=1)
    eog = mne.filter.filter_data(np.vstack([heog, veog]), fs, None, EOG_LP_HZ, verbose="error")
    x = e[:, [ci[c] for c in BLINK["channels"]]].mean(axis=1)
    peaks = detect_blinks(x, fs, list(BLINK["band"]), BLINK["threshold_mad"], BLINK["min_separation_s"])
    return {"heog": eog[0], "veog": eog[1], "peaks": peaks,
            "free": blink_free_mask(len(x), peaks, fs, BLINK["exclude_s"]),
            "veog_bf": slow_eog(e, chs, list(VEOG_UP), list(VEOG_DOWN), fs, EOG_LP_HZ),
            "raw": {"FP1": e[:, ci["FP1"]], "FPz": e[:, ci["FPz"]], "FP2": e[:, ci["FP2"]],
                    "F7-F8": heog, "FT9-FT10": e[:, ci["FT9"]] - e[:, ci["FT10"]]}}


def patch_ocular(s: dict[str, np.ndarray], fs: float, t0: np.ndarray, length_s: float = 1.0) -> np.ndarray:
    """``(n_windows, 11)`` in the order of :data:`OCULAR_FEATURES`, for windows of ``length_s`` starting at ``t0``."""
    n = int(round(length_s * fs))
    a = np.clip(np.round(t0 * fs).astype(int), 0, len(s["heog"]) - n)
    out = np.full((len(t0), len(OCULAR_FEATURES)), np.nan)
    for i, k in enumerate(a):
        sl = slice(k, k + n)
        out[i, 0], out[i, 1] = s["heog"][sl].mean(), s["veog"][sl].mean()
        out[i, 2] = float(((s["peaks"] >= k) & (s["peaks"] < k + n)).sum())
        fr = s["free"][sl]
        out[i, 3] = s["veog_bf"][sl][fr].mean() if fr.any() else np.nan
        j = 4
        for c in ("FP1", "FPz", "FP2", "F7-F8", "FT9-FT10"):
            f, p = periodogram(s["raw"][c][sl], fs=fs, window="hann")
            out[i, j] = np.log(p[(f >= 1) & (f <= 4)].mean())
            j += 1
            if "-" in c:
                out[i, j] = np.log(np.abs(np.diff(s["raw"][c][sl])).mean() * fs)
                j += 1
    return np.where(np.isfinite(out), out, np.nan)  # flat channel: log(0) -> missing
