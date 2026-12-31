"""Decision rules of the classifier battery, de-duplication of the notes and the inversion space."""

import numpy as np
import pandas as pd

from crossstim.bcmi.classifiers import battery as BT
from crossstim.bcmi.classifiers.features import de_names
from crossstim.bcmi.inversion import space as W
from crossstim.bcmi.music.notes import dedup, segment_cap


def test_injection_directions():
    series = [n for n in dict.fromkeys(de_names())]
    D = BT.directions(series)
    assert D["literature"].shape == (len(series), 2)
    assert np.allclose(np.linalg.norm(D["literature"], axis=0), 1.0)
    assert np.allclose(D["random"].T @ D["random"], np.eye(2))


def test_stop_rule_and_false_positive_limit():
    assert BT.pos_stop(160, 0) and BT.pos_stop(10, 40) and not BT.pos_stop(159, 39)
    T = BT.summarise(pd.DataFrame({"scheme": "PW", "valid": "within", "model": "enet", "target": "vote_quad",
                                   "encoding": "kinematic_secondary", "direction": "literature", "r": 0.1,
                                   "success": [True] * BT.FP_KMAX + [False] * (BT.N_FP - BT.FP_KMAX), "est": 0.0}))
    assert T.cp_hi.iloc[0] <= 0.075


def _sensitivity(rates: dict) -> pd.DataFrame:
    rows = [{"target": "stim_quad", "scheme": sc, "valid": va, "model": m, "encoding": "positive", "direction": d, "r": r, "rate": x}
            for (sc, va, m, r), x in rates.items() for d in BT.DIRS]
    return pd.DataFrame(rows)


def test_choice_takes_the_lowest_strength_then_the_order_of_schemes():
    T = _sensitivity({("SR", "within", "enet", 0.15): 0.9, ("PW", "within", "enet", 0.10): 0.85,
                      ("CW", "cw", "enet", 0.10): 0.85, ("PW", "loso", "lgbm", 0.20): 0.5})
    ch = BT.choose(T).set_index("validation")
    assert ch.loc["within"].primary_scheme == "PW" and ch.loc["within"].r == 0.10
    assert pd.isna(ch.loc["loso"].primary_scheme)


def test_models_noisy_without_signal_are_not_admitted():
    T = _sensitivity({("CW@L2", "cw", "enet", 0.15): 0.84, ("CW@L2", "cw", "lgbm", 0.10): 0.9})
    Z = pd.DataFrame({"target": "stim_quad", "scheme": "CW@L2", "valid": "cw", "model": ["enet", "lgbm"], "successes": [2, 7]})
    ch = BT.choose(T, Z).iloc[0]
    assert (ch.primary_scheme, ch.r, ch.models_passing) == ("CW@L2", 0.15, "enet")


def test_dedup_keeps_one_note_per_onset_group():
    notes = pd.DataFrame({"onset_s": [0.0, 0.01, 0.5, 0.51, 1.0], "offset_s": [0.4, 0.4, 0.9, 0.9, 1.4],
                          "pitch": [60, 64, 62, 67, 65], "velocity": [50, 80, 90, 70, 60]})
    d = dedup(notes, "ii", 0.02)
    assert d.pitch.tolist() == [64, 62, 65]  # highest velocity in each group
    capped = dedup(notes, "ii", segment_cap([(0.0, 0.0), (0.4, 0.02)]))
    assert capped.pitch.tolist() == [60, 64, 62, 65]


def test_inversion_space_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        u = W.snap(rng.random(W.D))
        kn, vol = W.knobs(2, u)
        assert np.allclose(W.unit(2, kn, vol), u)
