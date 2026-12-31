"""Zero-phase band filters and channel sets for the band and channel ablations."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import meta as FM


def bandpass(x: np.ndarray, band, fs: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth filter (``sosfiltfilt``) along the last axis.

    It is applied to the whole 30 s trial before windowing, so the windows carry no edge effects of their
    own. ``band = [0, hi]`` gives a low-pass filter, ``[lo, hi]`` a band-pass filter.
    """
    lo, hi = band
    if lo <= 0:
        sos = butter(order, hi, btype="lowpass", fs=fs, output="sos")
    else:
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def _random_pairs(n_pairs: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    pool = FM.CONTROL_PAIR_POOL
    pick = rng.choice(len(pool), size=n_pairs, replace=False)
    return [ch for i in sorted(pick) for ch in pool[i]]


def channel_drop_set(spec: str | None) -> list[str]:
    """Names of the channels removed by an ablation.

    - ``None``: no channel;
    - ``"border8"``: the eight border channels (Fp1, Fp2, F7, F8, FC5, FC6, T7, T8);
    - ``"frontal4"`` and ``"temporal4"``: the frontal (Fp1, Fp2, F7, F8) and the temporal
      (FC5, FC6, T7, T8) half of the border;
    - ``"rand8_d{k}"`` and ``"rand4_d{k}"``: four or two symmetric pairs of non-border channels drawn
      with seed ``k``, the matched control of ``border8`` and of the two halves.
    """
    if spec in (None, "", "none"):
        return []
    if spec == "border8":
        return list(FM.BORDER_CHANNELS)
    if spec == "frontal4":
        return ["FP1", "FP2", "F7", "F8"]
    if spec == "temporal4":
        return ["FC5", "FC6", "T7", "T8"]
    if spec.startswith("rand4_d"):
        return _random_pairs(2, 2_000 + int(spec[len("rand4_d"):]))
    if spec.startswith("rand8_d"):
        return _random_pairs(4, 1_000 + int(spec[len("rand8_d"):]))
    raise ValueError(f"unknown channel set: {spec}")


def kept_channels(all_channels: list[str], drop_spec: str | None) -> list[str]:
    drop = {FM.canonical_channel(c) for c in channel_drop_set(drop_spec)}
    allc = [FM.canonical_channel(c) for c in all_channels]
    missing = drop - set(allc)
    assert not missing, f"channels to remove are not in the montage: {missing}"
    return [c for c in allc if c not in drop]
