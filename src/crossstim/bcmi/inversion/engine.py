"""Evaluation of a configuration of the generator with the mixed models of the rating.

- Quantities: pieces of the twin (8 seeds of the chains x 2 velocity treatments, fixed seed base, so the same
  configuration always gives the same notes), averaged per configuration: notes per second, pauses, median pitch,
  pitch range, entropy; brought to the scale of the transcription with the lines of
  :func:`crossstim.bcmi.inversion.search.twin_to_kong` (pauses: identity).
- Model: the group-level fixed part of the mixed model (``E2`` for the mean rating, ``E2h`` for the final rating),
  in the space of the calibration session; the RMS level is the playback gain in dB, within the range shared by all
  categories [-2.29, +1.69] dB.
- Uncertainty: 25 draws of the fixed effects from N(beta, V); SD = sqrt(var valence + var arousal).
- Support: label of :class:`crossstim.bcmi.inversion.support.Support` on the twin quantities and on the raw
  prediction; predictions are clipped to [0, 9] for the distance.
"""

from __future__ import annotations

import json

import numpy as np

from crossstim.bcmi.inversion import space as W
from crossstim.bcmi.inversion.model import Linear
from crossstim.bcmi.inversion.support import Support, piece_features
from crossstim.bcmi.music import twin as T

GAIN_DB = (-2.29315, 1.69230)  # intersection of the playback ranges of the categories
SEED_BASE = 25050
FEATS = ["onset_rate_nopause", "pause_frac", "pitch_median", "pitch_range", "pc_entropy"]
DESIGN_FROM = {"X_onset_rate_nopause": ("onset_rate_nopause", 1.0), "X_pause_total_s": ("pause_frac", 20.0),
               "X_pitch_median": ("pitch_median", 1.0), "X_pitch_range": ("pitch_range", 1.0),
               "X_pc_entropy": ("pc_entropy", 1.0)}
SCALE_DUMMY = {"X_scale_chromatic_atonal": "chromatic_atonal", "X_scale_harmonic_minor": "harmonic_minor",
               "X_scale_pentatonic": "pentatonic", "X_scale_unquantized": "unquantized"}
ENGINE_FOR = {"final": "E2h", "mean": "E2"}


def gain_db(u7: float) -> float:
    return float(GAIN_DB[0] + float(u7) * (GAIN_DB[1] - GAIN_DB[0]))


class ContEngine:
    """Evaluate configurations (mode, u) with the models of the mean and final rating, on both axes."""

    def __init__(self, ev: W.TwinMeter, support: Support, kong_map: dict, fits: dict[str, dict], K: int = 8) -> None:
        self.ev, self.support, self.map, self.K = ev, support, kong_map, K
        self.lin = {}
        for tgt, e in ENGINE_FOR.items():
            for ax in ("valence", "arousal"):
                self.lin[(tgt, ax)] = Linear(fits[e], f"y_{tgt}_{ax}")
        self.cache: dict[str, dict] = {}

    def to_kong(self, f: str, v: float) -> float:
        m = self.map[f]
        return float(m["alpha"] + m["beta"] * v)

    def features(self, mode: int, u) -> dict:
        u = W.snap(u)
        kn, _ = W.knobs(mode, u)
        key = json.dumps([int(mode), [round(float(x), 6) for x in u[:7]]])
        if key not in self.cache:
            cat = self.ev.category_of(kn)  # only for the pause threshold of the measurement
            X = np.vstack([piece_features(self.ev.piece_raw(T.generate(self.ev.tw, [(kn, W.DUR)],
                                                                      W.config_seed(kn, k, SEED_BASE), vm), cat))
                           for k in range(self.K) for vm in W.VMODES])
            twin = np.nanmean(X, 0)
            self.cache[key] = {"knobs": kn, "twin": twin,
                               "kong": {f: (self.to_kong(f, v) if f != "pause_frac" else float(v))
                                        for f, v in zip(FEATS, twin, strict=True)}}
        return self.cache[key]

    def design(self, mode: int, feat: dict, gain: float) -> dict:
        x = {"X_phase_training": 0.0, "X_rms_db": gain}
        st = W.MODE_SCALE[int(mode)]
        for c, s in SCALE_DUMMY.items():
            x[c] = float(st == s)
        for c, (f, mult) in DESIGN_FROM.items():
            x[c] = feat["kong"][f] * mult
        return x

    def evaluate(self, mode: int, u, target: str) -> dict:
        u = W.snap(u)
        return self.from_features(mode, u, self.features(mode, u), gain_db(u[7]), target)

    def from_features(self, mode: int, u, feat: dict, g: float, target: str) -> dict:
        x = self.design(mode, feat, g)
        pv, ev_ = self.lin[(target, "valence")].predict(x)
        pa, ea = self.lin[(target, "arousal")].predict(x)
        lab = self.support.label(feat["twin"], W.MODE_SCALE[int(mode)], (pv, pa))
        return {"mode": int(mode), "u": [float(v) for v in u], "knobs": feat["knobs"], "gain_db": g,
                "scale": W.MODE_SCALE[int(mode)], "twin": dict(zip(FEATS, feat["twin"].tolist(), strict=True)),
                "kong": feat["kong"], "v_raw": pv, "a_raw": pa, "v": float(np.clip(pv, 0, 9)),
                "a": float(np.clip(pa, 0, 9)), "sd": float(np.sqrt(np.var(ev_) + np.var(ea))), "label": lab["label"],
                "nearest": int(lab["nearest_same_scale"]), "d_nearest": lab["d_nearest"],
                "outside": lab["features_outside"]}


def preset_points(ev: W.TwinMeter) -> list[tuple[int, np.ndarray]]:
    """The nine presets in the search space (tempo limited to 15-100 as by the truncating sliders, volume 0 dB)."""
    out = []
    u7 = (0.0 - GAIN_DB[0]) / (GAIN_DB[1] - GAIN_DB[0])
    for c in range(1, 10):
        kn = dict(ev.tw.presets[c])
        mode = int(kn["mode"])
        out.append((mode, W.unit(mode, {**kn, "tempo": min(max(int(kn["tempo"]), 15), 100)}, u7)))
    return out
