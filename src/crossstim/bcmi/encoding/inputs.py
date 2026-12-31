"""Inputs of the EEG foundation models from the signal of the final pipeline.

The 27-channel montage plus FCz (common average over 28, its own ICA with the chosen rule) is filtered and
resampled to 200 Hz, then cut in windows of 10 s inside the interval of every segment (non-overlapping and evenly
spaced: 20 s -> [0, 10], [10, 20]; 21 s -> [0, 10], [11, 21]).

- REVE: high-pass 0.5 Hz, z-score per channel over the run, clipped at +-15;
- LaBraM and CBraMod: band-pass 0.1-75 Hz or 0.3-75 Hz, units of 0.1 mV (V x 1e4), no z-score and no clipping.

Filters are applied at 250 Hz before the projection of the ICA (both are linear operations).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from crossstim.bcmi import paths
from crossstim.bcmi.encoding.reve import bank_names

SFREQ, WIN_S, CLIP, HP = 200.0, 10.0, 15.0, 0.5
BANDS_FM2 = {"labram": (0.1, 75.0), "cbramod": (0.3, 75.0)}


def segment_windows(length_s: float, win_s: float = 10.0) -> list[tuple[float, float]]:
    """Windows of ``win_s`` seconds, non-overlapping and evenly spaced, inside ``[0, length_s]``.

    ``n = floor(length / win)``; starts from 0 to ``length - win`` (20 s -> [0,10],[10,20]; 21 s -> [0,10],[11,21];
    40 s -> 4 windows).
    """
    n = int(math.floor(length_s / win_s + 1e-9))
    if n <= 0:
        return []
    if n == 1:
        return [(0.0, win_s)]
    step = (length_s - win_s) / (n - 1)
    return [(round(i * step, 9), round(i * step + win_s, 9)) for i in range(n)]


def window_bounds(start: int, n: int, fs_in: float, sfreq: float, win_s: float) -> list[tuple[int, int, float, float]]:
    """Windows of a segment ``[start, start + n)`` (samples at ``fs_in``) in samples at ``sfreq``.

    ``(a, b, t0_seg_s, t1_seg_s)`` with ``b - a = win_s * sfreq`` exactly.
    """
    s0 = int(round(start * sfreq / fs_in))
    wn = int(round(win_s * sfreq))
    out = []
    for t0, t1 in segment_windows(n / fs_in, win_s):
        a = s0 + int(round(t0 * sfreq))
        out.append((a, a + wn, t0, t1))
    return out


def zscore_clip(data: np.ndarray, clip: float = 15.0) -> tuple[np.ndarray, dict]:
    """z-score per channel (rows) over the whole run, then clipped at +-``clip``; statistics per channel."""
    data = np.asarray(data, dtype=np.float64)
    mu = data.mean(axis=1, keepdims=True)
    sd = data.std(axis=1, keepdims=True)
    if np.any(sd == 0):
        raise ValueError("flat channel: zero standard deviation")
    z = (data - mu) / sd
    frac = (np.abs(z) > clip).mean(axis=1)
    z = np.clip(z, -clip, clip).astype(np.float32)
    return z, {
        "mean": mu.ravel().tolist(),
        "std": sd.ravel().tolist(),
        "clip_frac": frac.tolist(),
    }


def window_table(run: str) -> list[dict]:
    """Windows of 10 s of every canonical segment of a run, at 200 Hz."""
    from crossstim.bcmi.data.cache import load_meta, load_segments, raw100_dir

    meta = load_meta(raw100_dir() / run.split("_")[0] / f"{run}.npz")
    out = []
    for s in load_segments(run):
        for k, (a, b, t0, t1) in enumerate(window_bounds(int(s["start"]), int(s["n"]), meta["fs_native"], SFREQ, WIN_S)):
            out.append({"window_id": f"{s['segment_id']}_w{k}", "segment_id": s["segment_id"], "trial_id": s["trial_id"],
                        "run_id": run, "subject": s["subject"], "phase": s["dataset"], "t0_run_s": a / SFREQ,
                        "t1_run_s": b / SFREQ, "t0_seg_s": t0, "t1_seg_s": t1})
    return out


def build_inputs(run: str) -> dict:
    """Windows of one run for REVE, LaBraM and CBraMod (``<work>/derived/fm_input/<model>/<phase>/<run>.npz``)."""
    import mne
    from scipy.signal import resample_poly

    from crossstim.bcmi.preprocessing import FRONTAL5, backprojection, car_with_fcz, load_run, remove_components

    phase = run.split("_", 1)[0]
    wt = window_table(run)
    raw, _meta, _fs = load_run(run, drop=FRONTAL5)
    r28 = car_with_fcz(raw)
    chs = list(r28.ch_names)
    ica = mne.preprocessing.read_ica(paths.derived("preproc", "ica_c27", f"{run}-ica.fif"), verbose="error")
    excl = [int(k) for k in np.load(paths.derived("preproc", "feat_c27", f"{run}.npz"))["excluded"]]
    out = {}
    for kind, (lo, hi) in {"reve": (HP, None), **BANDS_FM2}.items():
        X = r28.copy().filter(lo, hi, verbose="error").get_data()
        S, W = backprojection(ica, X)
        Xc = resample_poly(remove_components(X, S, W, excl), 4, 5, axis=1)
        if kind == "reve":
            x, stats = zscore_clip(Xc, CLIP)
        else:
            x = (Xc * 1e4).astype(np.float32)
            stats = {"abs_p99": float(np.percentile(np.abs(x), 99))}
        n, L = x.shape[1], int(WIN_S * SFREQ)
        starts = [int(round(w["t0_run_s"] * SFREQ)) for w in wt]
        if any(a < 0 or a + L > n for a in starts):
            raise ValueError(f"window outside the run: {run}")
        windows = np.stack([x[:, a : a + L] for a in starts]).astype(np.float32)
        target = paths.derived("fm_input", kind, phase, f"{run}.npz")
        tmp = target.with_name(target.name + ".tmp.npz")
        np.savez(tmp, windows=windows, win_table=np.array(json.dumps(wt)), ch_names=np.array(json.dumps(bank_names(chs))),
                 stats=np.array(json.dumps(stats, default=float)), sfreq=np.array(SFREQ))
        os.replace(tmp, target)
        out[kind] = float(np.abs(windows).max())
    return {"run": run, "n_windows": len(wt), "max_abs": out}
