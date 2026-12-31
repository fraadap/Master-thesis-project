"""Variance of the rating explained by the music and by the EEG (thesis table of the music and the EEG).

For a target and an axis, both evaluation schemes are run (folds by piece within each participant, and leave one
subject out). The tests compare out-of-fold predictions with the sums of squared errors aggregated per piece and
resampled over pieces (2 000 draws): the EEG alone against the constant and against the music, the music against the
constant, the EEG beyond the music and beyond the music plus the controls. The values are R2 relative to the constant
predictor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crossstim.bcmi.rating.decode import ALPHAS, audio_bootstrap, ci_p, loso_folds, stage1_cache, stage1_only, two_stage_multi, within_folds, within_r

N_BOOT = 2000
SEED_FOLDS = 26014
TESTS = (("alone", ("alone", "const")), ("alone_vs_music", ("alone", "music")), ("music_vs_const", ("music", "const")),
         ("beyond_music", ("bm", "music")), ("beyond_controls", ("bmc", "mc")), ("mc_vs_const", ("mc", "const")))
VARIANTS = ("primary", "still", "no_flagged", "no_encoding_heldout", "cal_only")


def music_eeg_tests(E: dict, target: str, k: str, variant: str, seed: int = SEED_FOLDS) -> list[dict]:
    """All tests of one target and axis (``k`` = ``v`` or ``a``) in one variant of the rows, for both schemes."""
    X, ctrl = (E["X_still"], E["ctrl_still"]) if variant == "still" else (E["X"], E["ctrl"])
    y = E[f"{target}_{k}"]
    m = np.isfinite(y) & np.isfinite(X).all(1) & np.isfinite(E["music"]).all(1) & np.isfinite(ctrl).all(1)
    if variant == "still":
        m &= E["has_still"]
    if variant == "no_flagged":
        m &= ~E["flagged"]
    if variant == "no_encoding_heldout":
        m &= ~E["encoding_heldout"]
    if variant == "cal_only":
        m &= E["phase"] == "cal"
    rows_all = np.flatnonzero(m)
    yy = np.where(np.isfinite(y), y, 0.0)
    out = []
    folds = {"within": within_folds(E["subject"], E["group"], E["strata"], E["trial"], rows_all, seed),
             "loso": loso_folds(E["subject"], rows_all, seed=seed)}
    mc = np.hstack([E["music"], ctrl])
    for sc, F in folds.items():
        caches = [stage1_cache(None, yy, F), stage1_cache(E["music"], yy, F), stage1_cache(mc, yy, F)]
        refs = [stage1_only(c, F, len(yy)) for c in caches]
        pt = two_stage_multi(X, yy, F, caches, ALPHAS)
        # rows with a prediction (within subject, subjects with fewer than 4 pieces are skipped: small subsets only)
        rows = rows_all[np.isfinite(pt[rows_all]).all(1) & np.isfinite(np.column_stack(refs)[rows_all]).all(1)]
        preds = {"const": refs[0][rows], "music": refs[1][rows], "mc": refs[2][rows], "alone": pt[rows, 0],
                 "bm": pt[rows, 1], "bmc": pt[rows, 2]}
        sse, _ = audio_bootstrap(yy[rows], preds, E["audio"][rows], N_BOOT, seed + 11)
        for test, (mod, ref) in TESTS:
            est, lo, hi, p = ci_p((sse[ref] - sse[mod]) / sse["const"])
            out.append({"target": target, "axis": k, "variant": variant, "scheme": sc, "test": test, "est": est, "lo": lo,
                        "hi": hi, "p": p, "n_rows": int(len(rows)), "n_audio": int(len(np.unique(E["audio"][rows])))})
        for name, p_ in (("alone", pt[:, 0]), ("music", refs[1]), ("beyond_music", pt[:, 1]), ("beyond_controls", pt[:, 2])):
            out.append({"target": target, "axis": k, "variant": variant, "scheme": sc, "test": f"r_within_{name}",
                        "est": within_r(yy[rows], p_[rows], E["subject"][rows]), "n_rows": int(len(rows))})
    return out


def holm_by_scheme(T: pd.DataFrame) -> pd.DataFrame:
    """Holm correction per scheme over targets x axes x {beyond the music, beyond music and controls}, primary rows."""
    T = T.copy()
    T["p_holm"] = np.nan
    fam = T[(T.variant == "primary") & T.test.isin(["beyond_music", "beyond_controls"])]
    for _sc, g in fam.groupby("scheme"):
        p = g.p.to_numpy()
        o = np.argsort(p)
        adj, run = np.empty(len(p)), 0.0
        for r_, i in enumerate(o):
            run = max(run, (len(p) - r_) * p[i])
            adj[i] = min(run, 1.0)
        T.loc[g.index, "p_holm"] = adj
    return T
