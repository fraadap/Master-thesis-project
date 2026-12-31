"""Musical parameters measured on de-duplicated notes and on distributions of pitch classes.

The scale templates come from the tables of the generator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crossstim.bcmi.music.generator import map_pitch, notes_table
from crossstim.bcmi.music.notes import ioi_logmean, jsd, pc_distribution, pc_hist_count, pitch_stats

SCALE_NAMES = {0: "chromatic_atonal", 1: "pentatonic", 2: "major", 3: "harmonic_minor", "none": "unquantized"}
RANGES = ((0, 120), (12, 120), (0, 127))


def pc_entropy(h: np.ndarray) -> float:
    """Shannon entropy (bits) of a distribution of pitch classes (maximum log2 12)."""
    p = np.asarray(h, float)
    p = p[p > 0] / p.sum() if p.sum() > 0 else p[p > 0]
    return float(-(p * np.log2(p)).sum()) if len(p) else float("nan")


def n_pc_used(h: np.ndarray, threshold: float = 0.02) -> int:
    """Number of classes with a share of at least ``threshold``."""
    return int((np.asarray(h, float) >= threshold).sum())


def scale_templates(
    pitches: np.ndarray, scales: list[list[int]]
) -> dict[tuple, np.ndarray]:
    """Templates (mode, root, range) -> distribution by count of the pitches ``pitches``.

    The pitches (those of ``training.mid``) pass through the table of the mode; the root shifts the classes (key mod
    12). Mode 0 includes the random semitone; ``none`` means no quantization.
    """
    out = {}
    for mode in (0, 1, 2, 3, "none"):
        table = list(range(12)) if mode == "none" else notes_table(scales[mode])
        for lo, hi in RANGES:
            base = map_pitch(np.asarray(pitches, int), lo, hi, table, 0, 0)
            q0 = pc_distribution(base, np.ones(len(base)), atonal=mode == 0)
            for root in range(12):
                out[(mode, root, (lo, hi))] = np.roll(q0, root)
    return out


def scale_match(h: np.ndarray, templates: dict[tuple, np.ndarray]) -> dict:
    """Closest template (JSD): scale type, root, JSD and margin over the best template of another scale type.

    An empty distribution gives NaN.
    """
    h = np.asarray(h, float)
    if h.sum() <= 0:
        return {
            "scale_type": None,
            "scale_root": np.nan,
            "scale_jsd": np.nan,
            "scale_margin": np.nan,
        }
    d = {k: jsd(h, q) for k, q in templates.items()}
    best = min(d, key=d.get)
    other = min(v for k, v in d.items() if k[0] != best[0])
    return {"scale_type": SCALE_NAMES[best[0]], "scale_root": int(best[1]), "scale_jsd": float(d[best]), "scale_margin": float(other - d[best])}


def window_features(notes: pd.DataFrame, t0: float, t1: float, templates: dict, pc_threshold: float = 0.02) -> dict:
    """Musical parameters in [t0, t1) from de-duplicated notes (onset_s, offset_s, pitch, velocity)."""
    w = notes[(notes.onset_s >= t0) & (notes.onset_s < t1)].sort_values("onset_s")
    on = w.onset_s.to_numpy(float)
    i = np.diff(on)
    h = pc_hist_count(w)
    ps = pitch_stats(w)
    v = w.velocity.to_numpy(float)
    dio = (w.offset_s.to_numpy(float)[:-1] - on[:-1]) / i if len(i) else np.array([])
    rec = {"n_notes": len(w), "ioi_logmean": ioi_logmean(on), "ioi_median": float(np.median(i)) if len(i) else np.nan,
           "onset_rate": len(w) / (t1 - t0), "ioi_cv": float(np.std(i) / np.mean(i)) if len(i) >= 2 else np.nan,
           "dur_ioi_ratio": float(np.median(dio)) if len(dio) else np.nan,
           "pc_entropy": pc_entropy(h) if h.sum() > 0 else np.nan, "n_pc_used": n_pc_used(h, pc_threshold) if h.sum() > 0 else np.nan,
           **scale_match(h, templates), "pitch_median": ps["pitch_p50"], "pitch_p5": ps["pitch_p5"], "pitch_p95": ps["pitch_p95"],
           "pitch_range": ps["pitch_p95"] - ps["pitch_p5"], "velocity_median": float(np.median(v)) if len(v) else np.nan,
           "velocity_iqr": float(np.quantile(v, 0.75) - np.quantile(v, 0.25)) if len(v) else np.nan}
    for k in range(12):
        rec[f"pc_dist_{k}"] = float(h[k])
    return rec


def rms_db(rms: np.ndarray, times: np.ndarray, t0: float, t1: float) -> float:
    """RMS level (dBFS) in the window from a frame RMS: ``10 log10(mean of rms^2)``."""
    k = (np.asarray(times) >= t0) & (np.asarray(times) < t1)
    p = float(np.mean(np.asarray(rms, float)[k] ** 2)) if k.any() else 0.0
    return 10 * np.log10(p) if p > 0 else float("nan")


def pause_features(
    onsets: np.ndarray, t0: float, t1: float, threshold_s: float
) -> dict:
    """Pauses in [t0, t1): intervals of at least ``threshold_s`` between consecutive onsets or at the window edges.

    The edges count from t0 to the first onset and from the last onset to t1. Returns ``pause_count``,
    ``pause_total_s``, ``ioi_logmean_nopause`` (geometric mean of the internal IOIs below the threshold; NaN with
    fewer than 2 IOIs) and ``onset_rate_nopause`` = onsets / (duration - pauses).
    """
    on = np.sort(np.asarray(onsets, float))
    on = on[(on >= t0) & (on < t1)]
    gaps = np.diff(np.r_[t0, on, t1])
    is_pause = gaps >= threshold_s
    internal = np.diff(on)
    keep = internal[(internal > 0) & (internal < threshold_s)]
    total = float(gaps[is_pause].sum())
    dur = (t1 - t0) - total
    return {"pause_count": int(is_pause.sum()), "pause_total_s": total,
            "ioi_logmean_nopause": float(np.exp(np.log(keep).mean())) if len(keep) >= 2 else float("nan"),
            "onset_rate_nopause": len(on) / dur if dur > 0 else float("nan")}


def merge_onsets(onsets: np.ndarray, window_s: float) -> np.ndarray:
    """Merged onsets: groups anchored to the first onset within ``window_s``; the first is kept."""
    on = np.sort(np.asarray(onsets, float))
    keep, anchor = [], -np.inf
    for t in on:
        if t - anchor > window_s + 1e-9:
            keep.append(t)
            anchor = t
    return np.asarray(keep)
