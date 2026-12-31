"""Support of a configuration of the generator, with three labels.

The reference is formed by pieces of the twin at the nine presets (200 per preset), measured like the candidates.
The quantities are the notes per second without pauses, the share of pauses, the median pitch, the pitch range and
the entropy of the pitch classes, plus the scale.

- heard: same scale as a category, and Mahalanobis distance of the mean of the pieces of the candidate from the
  centroid of the category (shared within-category covariance, Ledoit-Wolf) at most the 95th percentile of the
  distances of the reference pieces of that category from their centroid;
- interpolated: not heard, but every quantity inside [min, max] of the reference pieces and a scale observed at the
  presets;
- extrapolated: otherwise, or a prediction outside [0, 9].
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = ["onset_rate_nopause", "pause_frac", "pitch_median", "pitch_range", "pc_entropy"]
LABELS = ("heard", "interpolated", "extrapolated")


def piece_features(raw: dict) -> np.ndarray:
    """Vector of the quantities of a piece (:meth:`crossstim.bcmi.inversion.space.TwinMeter.piece_raw`)."""
    return np.array([raw["onset_rate_nopause"], raw["pause_total_s"] / 20.0, raw["pitch_median"], raw["pitch_range"],
                     raw["pc_entropy"]], float)


@dataclass
class Support:
    centroids: dict[int, np.ndarray]
    scales: dict[int, str]
    prec: np.ndarray
    q95: dict[int, float]
    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def fit(cls, pieces: dict[int, np.ndarray], scales: dict[int, str]) -> Support:
        from sklearn.covariance import LedoitWolf

        cents = {c: np.nanmean(X, 0) for c, X in pieces.items()}
        R = np.vstack([X - cents[c] for c, X in pieces.items()])
        R = R[np.isfinite(R).all(1)]
        prec = np.linalg.pinv(LedoitWolf().fit(R).covariance_)
        q95 = {}
        for c, X in pieces.items():
            X = X[np.isfinite(X).all(1)]
            d = np.sqrt(np.einsum("ij,jk,ik->i", X - cents[c], prec, X - cents[c]))
            q95[c] = float(np.quantile(d, 0.95))
        allx = np.vstack([X[np.isfinite(X).all(1)] for X in pieces.values()])
        return cls(cents, dict(scales), prec, q95, allx.min(0), allx.max(0))

    def distances(self, x: np.ndarray) -> dict[int, float]:
        return {c: float(np.sqrt((x - m) @ self.prec @ (x - m))) for c, m in self.centroids.items()}

    def label(self, x: np.ndarray, scale: str, pred: tuple[float, float] | None = None) -> dict:
        """Label of the mean ``x`` of the quantities of the pieces of a candidate, its ``scale`` and its prediction."""
        x = np.asarray(x, float)
        d = self.distances(x)
        same = {c: v for c, v in d.items() if self.scales[c] == scale}
        heard = [c for c, v in same.items() if v <= self.q95[c]]
        inside = bool(np.all((x >= self.lo) & (x <= self.hi)))
        out_pred = pred is not None and not all(0.0 <= p <= 9.0 for p in pred)
        if out_pred:
            lab = "extrapolated"
        elif heard:
            lab = "heard"
        elif inside and scale in set(self.scales.values()):
            lab = "interpolated"
        else:
            lab = "extrapolated"
        near = min(same, key=same.get) if same else min(d, key=d.get)
        out_feat = [f for f, v, lo, hi in zip(FEATURES, x, self.lo, self.hi, strict=True) if not lo <= v <= hi]
        return {"label": lab, "nearest_same_scale": near, "d_nearest": d[near], "q95_nearest": self.q95[near],
                "heard_categories": heard, "features_outside": out_feat, "prediction_outside_0_9": bool(out_pred)}

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps({"centroids": {str(c): v.tolist() for c, v in self.centroids.items()},
                                    "scales": {str(c): s for c, s in self.scales.items()}, "prec": self.prec.tolist(),
                                    "q95": {str(c): v for c, v in self.q95.items()}, "lo": self.lo.tolist(),
                                    "hi": self.hi.tolist(), "features": FEATURES}, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> Support:
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({int(c): np.array(v) for c, v in j["centroids"].items()}, {int(c): s for c, s in j["scales"].items()},
                   np.array(j["prec"]), {int(c): v for c, v in j["q95"].items()}, np.array(j["lo"]), np.array(j["hi"]))
