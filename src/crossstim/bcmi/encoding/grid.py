"""Time grid of the REVE tokens and the slow-EEG representation on the same grid.

REVE splits every window of 10 s at 200 Hz into patches of 200 samples with steps of 180 (1 s, 0.9 s): 11 patches,
the k-th covering ``[t0 + 0.9 k, t0 + 0.9 k + 1]`` s.

The slow EEG, the baseline without a model, is the waveform of the REVE input filtered between 1 and 4 Hz
(Butterworth of order 4, zero phase, per window, so with a transient at the edges of the window), reduced on every
patch to 10 means of 100 ms per channel.
"""

from __future__ import annotations

import numpy as np

SFREQ = 200
PATCH = 200
STEP = 180
STEP_S = STEP / SFREQ
BINS = 10
SLOW_BAND_HZ = (1.0, 4.0)


def n_patches(n_times: int) -> int:
    return (n_times - PATCH) // STEP + 1


def patch_starts(t0_seg: np.ndarray, n_patch: int) -> np.ndarray:
    """Start of every patch in seconds from the start of the segment, ``(N, P)``."""
    return np.asarray(t0_seg, float)[:, None] + STEP_S * np.arange(n_patch)[None, :]


def _bandpass(windows: np.ndarray, lo: float, hi: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, [lo, hi], btype="band", fs=SFREQ, output="sos")
    return sosfiltfilt(sos, np.asarray(windows, np.float64), axis=-1)


def _bins(x: np.ndarray, bins: int = BINS) -> np.ndarray:
    n, c, t = x.shape
    p = n_patches(t)
    idx = np.arange(PATCH)[None, :] + STEP * np.arange(p)[:, None]
    return x[:, :, idx].reshape(n, c, p, bins, PATCH // bins).mean(axis=-1)


def band_wave_patches(windows: np.ndarray, lo: float = SLOW_BAND_HZ[0], hi: float = SLOW_BAND_HZ[1]) -> np.ndarray:
    """Band-passed waveform on the patch grid: ``(N, C, T)`` -> ``(N, C, P, 10)``."""
    return _bins(_bandpass(windows, lo, hi))
