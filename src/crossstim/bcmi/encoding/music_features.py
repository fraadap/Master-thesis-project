"""Interpretable dynamic parameters of the music per patch of the token grid.

For a WAV and a start ``t`` (s from the start of the WAV), on the window ``[t, t + 1]``: from the audio (librosa,
22.05 kHz, hop 512) log RMS, spectral flux, log spectral centroid and onset density; from the de-duplicated
transcription the number of notes, mean pitch and pitch range of the sounding notes, mean velocity, median
inter-onset interval and polyphony.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AUDIO_FEATURES = ("log_rms", "spectral_flux", "log_centroid", "onset_density")
KONG_FEATURES = ("n_notes", "pitch_mean", "pitch_range", "velocity_mean", "ioi_median", "polyphony")
DYNAMIC = AUDIO_FEATURES + KONG_FEATURES
SR, HOP = 22050, 512


SILENCE = {
    "log_rms": float(np.log(1e-6)),
    "spectral_flux": 0.0,
    "log_centroid": 0.0,
    "onset_density": 0.0,
}


class AudioFrames:
    """Per-frame features of a WAV, for means over arbitrary windows."""

    def __init__(self, path: Path) -> None:
        import librosa

        y, _ = librosa.load(path, sr=SR, mono=True)
        self.duration = len(y) / SR
        rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
        onset_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        cent = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=HOP)[0]
        n = min(len(rms), len(onset_env), len(cent))
        self.t = librosa.frames_to_time(np.arange(n), sr=SR, hop_length=HOP)
        self.f = {"log_rms": np.log(rms[:n] + 1e-6), "spectral_flux": onset_env[:n],
                  "log_centroid": np.log(cent[:n] + 1.0)}
        self.onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SR, hop_length=HOP, units="time")

    def window(self, t: float) -> dict[str, float]:
        if t + 1.0 <= 0 or t >= self.duration:
            return dict(SILENCE)
        m = (self.t >= t) & (self.t < t + 1.0)
        frac = (
            min(t + 1.0, self.duration) - max(t, 0.0)
        ) / 1.0  # part of the window inside the WAV
        out = {}
        for k, v in self.f.items():
            val = float(v[m].mean()) if m.any() else SILENCE[k]
            out[k] = frac * val + (1 - frac) * SILENCE[k]
        out["onset_density"] = float(
            ((self.onsets >= t) & (self.onsets < t + 1.0)).sum()
        )
        return out


def kong_window(notes: pd.DataFrame, t: float) -> dict[str, float]:
    on, off = notes.onset_s.to_numpy(), notes.offset_s.to_numpy()
    in_win = (on >= t) & (on < t + 1.0)
    sounding = (on < t + 1.0) & (off > t)
    ioi_on = np.sort(on[(on >= t - 1.0) & (on < t + 1.0)])
    grid = t + np.arange(100) / 100
    poly = ((on[None, :] <= grid[:, None]) & (off[None, :] > grid[:, None])).sum(axis=1).mean() if len(on) else 0.0
    p = notes.pitch.to_numpy()[sounding]
    v = notes.velocity.to_numpy()[in_win]
    return {"n_notes": float(in_win.sum()), "pitch_mean": float(p.mean()) if len(p) else 0.0,
            "pitch_range": float(p.max() - p.min()) if len(p) else 0.0, "velocity_mean": float(v.mean()) if len(v) else 0.0,
            "ioi_median": float(np.median(np.diff(ioi_on))) if len(ioi_on) >= 2 else 0.0, "polyphony": float(poly)}


def wav_features(wav: Path, kong_csv: Path, starts: np.ndarray) -> np.ndarray:
    """``(len(starts), 10)`` dynamic features for windows starting at ``starts`` (s from the start of the WAV)."""
    af = AudioFrames(wav)
    notes = pd.read_csv(kong_csv) if kong_csv.exists() else pd.DataFrame(columns=["onset_s", "offset_s", "pitch", "velocity"])
    rows = []
    for t in starts:
        a = af.window(float(t))
        k = kong_window(notes, float(t)) if float(t) + 1.0 > 0 else {f: 0.0 for f in KONG_FEATURES}
        rows.append([a[f] for f in AUDIO_FEATURES] + [k[f] for f in KONG_FEATURES])
    return np.asarray(rows, float)
