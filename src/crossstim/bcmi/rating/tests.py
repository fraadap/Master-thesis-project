"""Tests of the EEG indices against the rating and the category, shared by the battery and the analysis of the real data.

Every index is tested against the category of the piece (``D2i``) and against the rating (``D2ii``), with and
without the kinematic, ocular and muscle controls; on the divergent segments the cell of the rating is tested beyond
the category (``D3``); the ``D4`` variants use only the windows in which the cursor is still.
"""

from __future__ import annotations

from crossstim.bcmi.rating.table import AX, CONTROLS

PAIRS = [(i, ax) for i in ("Fmtheta", "FAA", "Palpha", "FbetaA") for ax in ("valence", "arousal")]
PAIRS += [("valence_eeg", "valence"), ("arousal_eeg", "arousal")]
PAIRS += [(i, ax) for i in ("Ftheta_lat", "Ftheta_lat_noF7F8") for ax in ("valence", "arousal")]


def family_alpha(index: str) -> float:
    if index.endswith("_eeg") or index.startswith("Ftheta_lat"):
        return 0.05 / 4
    return 0.05 / 8


def tests_for(index: str, ax: str) -> list[dict]:
    k = AX[ax]
    al = family_alpha(index)
    ctl = list(CONTROLS)
    ctl_s = [f"{c}_still" for c in ctl]
    enc_c = {"level": f"enc_level_{k}", "level_lag": f"enc_lag_{k}", "still_only": f"enc_stillonly_{k}", "audio_cat": f"enc_cat_{k}", "negative": f"enc_neg_{k}"}
    enc_s = {"level": f"enc_level_{k}", "level_lag": f"enc_lag_{k}_still", "still_only": f"enc_stillonly_{k}_still", "audio_cat": f"enc_cat_{k}", "negative": f"enc_neg_{k}_still"}
    i, ist = index, f"{index}_still"
    cat, y, cell = ["cat_v", "cat_a"], ["y_v", "y_a"], ["cell_v", "cell_a"]
    return [
        {"name": "D2i", "resp": i, "terms": [*cat, "phase"], "coefs": [{"name": f"cat_{k}", "alpha": al}], "encodings": enc_c},
        {"name": "D2i_ctrl", "resp": i, "terms": [*cat, "phase", *ctl], "coefs": [{"name": f"cat_{k}", "alpha": al}], "encodings": enc_c},
        {"name": "D2ii", "resp": i, "terms": [*y, "phase"], "coefs": [{"name": f"y_{k}", "alpha": al}], "encodings": enc_c},
        {"name": "D2ii_ctrl", "resp": i, "terms": [*y, "phase", *ctl], "coefs": [{"name": f"y_{k}", "alpha": al}], "encodings": enc_c},
        {"name": "D3_ctrl", "resp": i, "subset": "divergent", "terms": [*cat, *cell, "phase", *ctl],
         "coefs": [{"name": f"cell_{k}", "alpha": al}, {"name": f"cat_{k}", "alpha": al}], "encodings": enc_c},
        {"name": "D4_D2i_ctrl", "resp": ist, "terms": [*cat, "phase", *ctl_s], "coefs": [{"name": f"cat_{k}", "alpha": al}], "encodings": enc_s},
        {"name": "D4_D2ii_ctrl", "resp": ist, "terms": [*y, "phase", *ctl_s], "coefs": [{"name": f"y_{k}", "alpha": al}], "encodings": enc_s},
        {"name": "D4_D3_ctrl", "resp": ist, "subset": "divergent", "terms": [*cat, *cell, "phase", *ctl_s],
         "coefs": [{"name": f"cell_{k}", "alpha": al}, {"name": f"cat_{k}", "alpha": al}], "encodings": enc_s},
    ]
