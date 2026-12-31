"""Classical features: differential entropy (DE) and hemispheric asymmetries (DASM, RASM).

DE is computed on 1 s segments in five bands and averaged over each window; the windows follow the
order of :func:`crossstim.faced.windows.make_windows` without overlap. The features are computed on the
signal in microvolts (``scale=1``), so DE is positive in practice and RASM is well defined.
"""
from __future__ import annotations

import numpy as np

from . import meta as FM
from .filters import bandpass

BANDS5 = [(1, 4), (4, 8), (8, 14), (14, 30), (30, 45)]


def _split_windows(x: np.ndarray, win: int) -> np.ndarray:
    """(n_tr, C, T) -> (n_tr, n_win, C, win), without overlap."""
    n_tr, C, T = x.shape
    k = T // win
    return x[:, :, :k * win].reshape(n_tr, C, k, win).transpose(0, 2, 1, 3)


def differential_entropy(trials: np.ndarray, fs: int, win_s: float, seg_s: float = 1.0,
                         bands=BANDS5) -> np.ndarray:
    """DE = 0.5 log(2 pi e var) of the band-filtered signal, on segments of ``seg_s`` averaged over the
    window. Returns (n_tr, n_win, C, n_bands)."""
    win, seg = int(win_s * fs), int(seg_s * fs)
    assert win % seg == 0
    out = []
    for b in bands:
        xb = bandpass(trials, b, fs)
        w = _split_windows(xb, win)                                  # (n_tr, n_win, C, win)
        s = w.reshape(*w.shape[:3], win // seg, seg)
        var = s.var(axis=-1) + 1e-12
        de = 0.5 * np.log(2 * np.pi * np.e * var)
        out.append(de.mean(axis=-1))
    return np.stack(out, axis=-1).astype(np.float32)


def asymmetry(de: np.ndarray, channels: list[str], pairs=FM.EEG_SYMMETRIC_PAIRS):
    """DASM = DE_left - DE_right and RASM = DE_left / DE_right on the symmetric pairs present in
    ``channels``. A RASM denominator below 1e-6 in absolute value is replaced by 1e-6. ``de``: (..., C, B)."""
    chans = [FM.canonical_channel(c) for c in channels]
    pairs = [(left, right) for left, right in pairs if left in chans and right in chans]
    li = [chans.index(left) for left, _ in pairs]
    ri = [chans.index(right) for _, right in pairs]
    L, R = de[..., li, :], de[..., ri, :]
    dasm = L - R
    safe = np.where(np.abs(R) < 1e-6, 1e-6, R)
    rasm = L / safe
    return dasm, rasm


def feature_matrix(kind: str, trials: np.ndarray, channels: list[str], fs: int, win_s: float) -> np.ndarray:
    """Features of every window, (n_tr * n_win, F), trial-major. Columns: DE (channel x band), then DASM
    and RASM (pair x band)."""
    if kind != "de_asym":
        raise ValueError(kind)
    de = differential_entropy(trials, fs, win_s)
    dasm, rasm = asymmetry(de, channels)
    F = np.concatenate([de.reshape(*de.shape[:2], -1), dasm.reshape(*dasm.shape[:2], -1),
                        rasm.reshape(*rasm.shape[:2], -1)], axis=-1)
    return F.reshape(-1, F.shape[-1])
