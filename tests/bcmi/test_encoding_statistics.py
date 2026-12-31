"""Statistics of the encoding: 2AFC over pieces, bootstrap table and the injected signal."""

import numpy as np
import torch

from crossstim.bcmi.encoding import comparison as CMP
from crossstim.bcmi.encoding.data import groups_by_spread


def _predictions(signal: float, seed: int, n: int = 60) -> dict:
    rng = np.random.default_rng(seed)
    folds = []
    for s in (0, 1, 2):
        perm = rng.permutation(n)
        for f in range(5):
            te = np.sort(perm[f::5])
            obs = rng.normal(size=(len(te), 22, 5))
            pred = signal * obs + rng.normal(size=obs.shape)
            folds.append({"seed": s, "fold": f, "te": te, "pred_c": torch.tensor(pred).float(),
                          "obs_c": torch.tensor(obs).float()})
    return {"folds": folds, "subject_of_row": np.repeat(np.arange(4), n // 4),
            "audio": np.array([f"a{i % 20}" for i in range(n)])}


def test_injection_gain_matches_the_dimensions():
    assert [round(CMP.injection_gain(d), 6) for d in (280, 5600, 14336)] == [0.028106, 0.006285, 0.003928]


def test_2afc_is_one_for_exact_predictions():
    mats = CMP.comparison_mats(_predictions(1e6, 0))
    afc = CMP.afc_weighted(mats[0], None)
    assert len(afc) == 4 and all(np.isclose(v, 1.0) for v in afc.values())


def test_table_and_paired_difference(monkeypatch):
    monkeypatch.setattr(CMP, "B", 200)
    preds = {"slow_1_4": _predictions(0.08, 1), "reve_L22": _predictions(0.08, 1), "reve_random_L22": _predictions(0.0, 2)}
    table, diffs = CMP.summary(preds, {k: True for k in preds})
    row = table.set_index("representation").loc["slow_1_4"]
    assert row.ci_lo <= row.afc <= row.ci_hi and row.afc > 0.6
    assert not table.set_index("representation").loc["labram_L12"].check_passed
    same = diffs[(diffs.a == "reve_L22") & (diffs.b == "slow_1_4")].iloc[0]
    assert same["diff"] == 0 and same.ci_lo == 0 and same.ci_hi == 0
    worse = diffs[(diffs.a == "reve_random_L22") & (diffs.b == "reve_L22")].iloc[0]
    assert worse.ci_hi < 0 and worse.p_one_sided > 0.95


def test_alignment_groups_by_spread():
    lab = groups_by_spread(np.array([0.0, 0.1, 0.24, 0.5, 0.6]), 0.25)
    assert lab.tolist() == [0, 0, 0, 1, 1]


def test_cbramod_random_weights_are_not_evaluated(monkeypatch):
    monkeypatch.setattr(CMP, "B", 50)
    preds = {k: _predictions(0.08, i) for i, k in enumerate(("slow_1_4", "cbramod_L12", "cbramod_random_L12"))}
    table, diffs = CMP.summary(preds, {k: True for k in preds})
    row = table.set_index("representation").loc["cbramod_random_L12"]
    assert row.check_passed and not row.evaluated
    assert "cbramod_random_L12" not in set(diffs.a) | set(diffs.b)
