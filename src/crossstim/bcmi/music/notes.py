"""Monophonic decoding of the piano transcriptions and measurements on note tables.

The generator plays one note per beat of its ``metro``: transcribed notes whose onsets fall within a window ``w``
from the onset that opens the group (anchor) are a single event, and one of them is kept. The group is anchored to its
first note, so two notes with onsets more than ``w`` apart are never merged. Rules: ``i`` lowest pitch, ``ii``
highest velocity, ``iii`` melodic continuity (closest to the last kept note; first group with ``ii``). No rule uses
predictions of register or scale.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

RULES = ("i", "ii", "iii")


def _choose(
    pitch: np.ndarray, vel: np.ndarray, rule: str, last_pitch: int | None
) -> int:
    """Index (within the group) of the kept note; ties are broken deterministically."""
    if rule == "i":
        return int(np.lexsort((-vel, pitch))[0])  # lowest pitch, then highest velocity
    if rule == "ii" or (rule == "iii" and last_pitch is None):
        return int(np.lexsort((pitch, -vel))[0])  # highest velocity, then lowest pitch
    if rule == "iii":
        return int(np.lexsort((pitch, -vel, np.abs(pitch - last_pitch)))[0])
    raise ValueError(f"unknown dedup rule {rule!r}")


def group_ids(onset_s: np.ndarray, w: float | Callable[[float], float]) -> np.ndarray:
    """Group of every onset (sorted onsets): a new group starts when onset - anchor > w(anchor)."""
    on = np.asarray(onset_s, float)
    g = np.empty(len(on), int)
    gid, anchor, wa = -1, -np.inf, 0.0
    for i, t in enumerate(on):
        if t - anchor > wa + 1e-9:
            gid, anchor = gid + 1, t
            wa = float(w(t)) if callable(w) else float(w)
        g[i] = gid
    return g


def dedup(
    notes: pd.DataFrame, rule: str, w: float | Callable[[float], float]
) -> pd.DataFrame:
    """One note per group of onsets (columns onset_s, offset_s, pitch, velocity).

    ``w`` is in seconds, constant or a function of the onset of the anchor (cap per state). Output order and index are
    stable.
    """
    if rule not in RULES:
        raise ValueError(f"unknown dedup rule {rule!r}")
    d = notes.sort_values(["onset_s", "pitch"], kind="mergesort").reset_index(drop=True)
    if d.empty:
        return d
    g = group_ids(d.onset_s.to_numpy(float), w)
    p, v = d.pitch.to_numpy(int), d.velocity.to_numpy(float)
    keep, last = [], None
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(d)]
    for a, b in zip(starts, ends, strict=True):
        k = a + _choose(p[a:b], v[a:b], rule, last)
        keep.append(k)
        last = int(p[k])
    return d.iloc[keep].reset_index(drop=True)


def segment_cap(boundaries: list[tuple[float, float]]) -> Callable[[float], float]:
    """Piecewise ``w_eff(t)``: ``boundaries`` = [(t_start, w), ...] in increasing order of t_start."""
    b = sorted(boundaries)

    def w(t: float) -> float:
        cur = b[0][1]
        for t0, wv in b:
            if t >= t0:
                cur = wv
        return cur

    return w


def pc_distribution(
    pitch: np.ndarray, weight: np.ndarray, atonal: bool = False
) -> np.ndarray:
    """Distribution of the 12 pitch classes weighted by ``weight``.

    With ``atonal`` every note splits its weight between its class and the next one (random semitone 0/1 with equal
    probability).
    """
    pc, w = np.asarray(pitch, int) % 12, np.asarray(weight, float)
    h = np.bincount(pc, weights=w, minlength=12)
    if atonal:
        h = 0.5 * h + 0.5 * np.roll(h, 1)
    s = h.sum()
    return h / s if s > 0 else h


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in base 2 (in [0, 1]) between two distributions (normalized)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: list[float]) -> list[float]:
    """Weighted quantiles (interpolation on the step cumulative distribution, midpoint)."""
    o = np.argsort(x)
    x, w = np.asarray(x, float)[o], np.asarray(w, float)[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [float(np.interp(q, c, x)) for q in qs]


def pitch_stats(df: pd.DataFrame) -> dict:
    """Pitches p5/p50/p95 by number of notes (NaN if empty)."""
    if len(df) == 0:
        return {"pitch_p5": np.nan, "pitch_p50": np.nan, "pitch_p95": np.nan}
    q = weighted_quantiles(
        df.pitch.to_numpy(float), np.ones(len(df)), [0.05, 0.5, 0.95]
    )
    return {"pitch_p5": q[0], "pitch_p50": q[1], "pitch_p95": q[2]}


def pc_hist_count(df: pd.DataFrame) -> np.ndarray:
    """Distribution of the pitch classes by number of notes (sums to 1; zeros if empty)."""
    h = np.bincount(df.pitch.to_numpy(int) % 12, minlength=12).astype(float)
    return h / h.sum() if h.sum() > 0 else h


def ioi_logmean(onsets: np.ndarray) -> float:
    """Tempo statistic: exp(mean of log IOI) between consecutive (de-duplicated) onsets.

    NaN with fewer than 3 onsets.
    """
    o = np.sort(np.asarray(onsets, float))
    i = np.diff(o)
    i = i[i > 0]
    return float(np.exp(np.log(i).mean())) if len(o) >= 3 and len(i) else float("nan")
