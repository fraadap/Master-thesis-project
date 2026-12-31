"""Linear mixed model from the parameters of the music to the rating, fitted in R with lme4.

The fixed effects are the phase of the session, the scale (against major) and six measured parameters: notes per
second without pauses, total pause, median pitch, pitch range and entropy of the pitch classes in raw form, and the
RMS level as deviation within phase and category. The model has uncorrelated random intercepts and slopes for the
participants and a random intercept for the piece:

    y ~ X + (1 + X || subject) + (1 | audio_id)

Two targets are modeled per axis: the mean rating of the segment (design ``E2``) and the final rating (design
``E2h``, in which the note rates of the two fastest states, whose tempo could not be measured, come from the twin
brought to the scale of the transcription).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from crossstim.bcmi import paths

SCALES_NONREF = ["chromatic_atonal", "harmonic_minor", "pentatonic", "unquantized"]  # reference level: major
E2_TOTAL = ["onset_rate_nopause", "pause_total_s", "pitch_median", "pitch_range", "pc_entropy"]
YS = {"y_final_valence": "final_valence", "y_final_arousal": "final_arousal", "y_mean_valence": "mean_valence",
      "y_mean_arousal": "mean_arousal"}
R_DIR = paths.REPO_ROOT / "r"


def design(D: pd.DataFrame, engine: str, twin_to_kong: dict | None = None) -> pd.DataFrame:
    """Fixed-effect design of ``E2`` (mean rating) or ``E2h`` (final rating) in raw units."""
    X = pd.DataFrame({"phase_training": (D.dataset == "training").astype(float)})
    for s in SCALES_NONREF:
        X[f"scale_{s}"] = (D.scale_type == s).astype(float)
    for f in E2_TOTAL:
        X[f] = D[f"{f}_raw"].to_numpy(float)
    if engine == "E2h":  # note rates of the two fastest states taken from the twin, on the transcription scale
        g = twin_to_kong["onset_rate_nopause"]
        m = D.state.isin([7, 8]).to_numpy() & ~D.onset_rate_nopause_valid.to_numpy(bool)
        X.loc[m, "onset_rate_nopause"] = g["alpha"] + g["beta"] * X.loc[m, "onset_rate_nopause"]
    X["rms_db"] = D.rms_db_within.to_numpy(float)
    return X


def run_r(script: str, args: list[str], frame: pd.DataFrame | None = None, keep: Path | None = None) -> dict:
    """Run ``r/<script>`` with Rscript (``RSCRIPT`` or the one on the PATH).

    ``frame`` is written to a temporary CSV passed as ``{data}``; the JSON output is read from ``{out}``.
    """
    rscript = os.environ.get("RSCRIPT", "Rscript")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data, out = tmp / "d.csv", (keep or tmp / "o.json")
        if frame is not None:
            frame.to_csv(data, index=False, lineterminator="\n")
        a = [x.replace("{data}", str(data)).replace("{out}", str(out)) for x in args]
        r = subprocess.run([rscript, str(R_DIR / script), *a], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-4000:])
        return json.loads(Path(out).read_text(encoding="utf-8"))


def fit_mixed(D: pd.DataFrame, engine: str, out: Path, twin_to_kong: dict | None = None) -> dict:
    """Fit the mixed model of ``engine`` on all rows (cached in ``out``)."""
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    X = design(D, engine, twin_to_kong)
    keep = [c for c in X.columns if X[c].std() > 0]
    fr = pd.DataFrame({f"X_{c}": X[c].to_numpy(float) for c in keep})
    for k, c in YS.items():
        fr[k] = D[c].to_numpy(float)
    fr["subject"], fr["audio_id"], fr["train"] = D.subject.to_numpy(), D.audio_id.to_numpy(), 1
    out.parent.mkdir(parents=True, exist_ok=True)
    return run_r("lmm_fit.R", ["{data}", "{out}"], fr, keep=out)


class Linear:
    """Fixed part of a fitted mixed model (one target column), with draws of the fixed effects."""

    def __init__(self, fit: dict, yk: str, n_ens: int = 25, seed: int = 25060) -> None:
        f = fit[yk]
        self.cols = list(fit["mu"])
        self.mu = np.array([fit["mu"][c] for c in self.cols])
        self.sd = np.array([fit["sd"][c] for c in self.cols])
        names = [n for n in f["names"] if n != "(Intercept)"]
        if names != self.cols:
            raise ValueError(f"column order differs: {names} vs {self.cols}")
        self.b = np.r_[f["fixef"]["(Intercept)"], [f["fixef"][n] for n in names]]
        self.draws = np.random.default_rng(seed).multivariate_normal(self.b, np.array(f["vcov"]), n_ens)

    def z(self, x: dict) -> np.ndarray:
        return np.r_[1.0, (np.array([x[c] for c in self.cols]) - self.mu) / self.sd]

    def predict(self, x: dict) -> tuple[float, np.ndarray]:
        """Point prediction and the predictions of the draws of the fixed effects."""
        z = self.z(x)
        return float(self.b @ z), self.draws @ z

    def slope_raw(self, col: str) -> float:
        """Slope of a predictor in raw units."""
        j = self.cols.index(col)
        return float(self.b[1 + j] / self.sd[j])
