"""Final encoding models, fixed on the development pieces and evaluated once on the held-out pieces.

The target is the response shared by the listeners in the tokens of REVE-Base at layer 10 (5 correlated components
after a PCA chosen in the inner cross-validation, with the kinematics of the cursor removed). Two models were fixed
during development:

- ``overall``: MERT-95M features (layer and PCA size chosen in the inner cross-validation) with a banded ridge;
- ``interpretable``: the interpretable parameters (10 dynamic parameters, envelope features and the static design of
  the piece) with an MLP per patch.

Each model is fitted with three seeds on all development rows and scored on the held-out rows with the per-participant
2AFC; the ceiling is the identification from the response of the other listeners on the development pieces.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from crossstim.bcmi.encoding import data as wd
from crossstim.bcmi.encoding.metrics import subject_metrics
from crossstim.bcmi.encoding.models import banded_ridge, build_features
from crossstim.bcmi.encoding.nets import _build, fit_predict_net, train
from crossstim.bcmi.encoding.targets import build_target, ceilings

DEVICE = wd.DEVICE
SEEDS = (0, 1, 2)
FINAL_SEED = 18018
DIMS = [64, 128, 256, 512, 1024]
MODELS = {"overall": {"families": "mert95", "arch": "A1"},
          "interpretable": {"families": "e4+f0extra+mp", "arch": "A2"}}


def target_inputs(idx: wd.TokenIndex, rows: pd.DataFrame, parts: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw tokens of REVE-Base at layer 10 and the movement regressors of the rows."""
    tokens = wd.token_dir("reve-base", 10)
    X = wd.load_raw(idx, tokens, parts=parts, allow_test="test" in parts)
    R = wd.motor_rows(rows, wd.token_dir("reve-base", 22))
    return torch.as_tensor(X, device=DEVICE), torch.as_tensor(R, device=DEVICE)


def ceiling(idx: wd.TokenIndex) -> dict:
    """Ceilings on the development rows (5 folds by piece)."""
    rows = wd.select(idx)
    st = wd.structure(rows)
    X, R = target_inputs(idx, rows, ("dev",))
    return ceilings(X, st, rows, R, DIMS, FINAL_SEED, normalise=True)


def final_mlp(Ftr, Ttr, S, prm, epochs, seed, n_subj, with_subject):
    """Last step of :func:`fit_predict_net` repeated to keep the model (same seed: same weights)."""
    K, q = Ftr.shape[1], Ttr.shape[-1]
    torch.manual_seed(seed)
    m = _build(prm, Ftr.shape[-1], n_subj, q, with_subject).to(DEVICE)
    train(m, Ftr.reshape(-1, Ftr.shape[-1]).float(), torch.as_tensor(np.repeat(S, K), device=DEVICE, dtype=torch.long),
          Ttr.reshape(-1, q).float(), prm["lr"], prm["wd"], epochs=epochs)
    return m


def evaluate(name: str, idx: wd.TokenIndex, p_final: pd.DataFrame) -> pd.DataFrame:
    """Fit a final model on the development rows with every seed and score it on the held-out rows."""
    spec = MODELS[name]
    families = spec["families"].split("+")
    rows = wd.select(idx, ("dev", "test"), allow_test=True)
    dev, test = np.flatnonzero(rows.part.to_numpy() == "dev"), np.flatnonzero(rows.part.to_numpy() == "test")
    st = wd.structure(rows)
    X, R = target_inputs(idx, rows, ("dev", "test"))
    store = wd.load_store(rows, families, p_final)
    tgt = build_target(X, st, rows, R, dev, test, DIMS, 5, FINAL_SEED, True)
    del X
    audio = rows.audio.to_numpy()
    subjects = np.array(sorted(rows.subject.unique()))
    mu = tgt["T_tr"].mean(dim=(0, 1))
    n_subj = int(st.subject.max()) + 1
    per = []
    for k in SEEDS:
        seed = FINAL_SEED + 1000 * k
        Ftr, Fte, bands, choice = build_features(store, families, R, st, dev, test, tgt["T_tr"], audio[dev], seed)
        if spec["arch"] == "A1":
            pred, _ = banded_ridge(Ftr, tgt["T_tr"], Fte, bands, audio[dev], seed)
        else:
            _, inf = fit_predict_net(Ftr, tgt["T_tr"], st.subject[dev], audio[dev], Ftr[:1], st.subject[dev][:1], n_subj,
                                     False, seed, 30)
            m = final_mlp(Ftr, tgt["T_tr"], st.subject[dev], inf["params"], inf["epochs"], seed, n_subj, False)
            m.eval()
            with torch.no_grad():
                K = Fte.shape[1]
                pred = m(Fte.reshape(-1, Fte.shape[-1]).float(),
                         torch.as_tensor(np.repeat(st.subject[test], K), device=DEVICE, dtype=torch.long))
                pred = pred.double().reshape(len(test), K, -1)
        met = subject_metrics(pred, tgt["T_te"], mu, subjects[st.subject[test]], audio[test], None, afc=True)
        per.append(met.assign(seed=k, model=name, choice=str(choice)))
    return pd.concat(per)


def test_summary(tab: pd.DataFrame) -> dict:
    """Per model: mean 2AFC of every participant over the seeds, its median, participants above chance and the
    one-sided Wilcoxon test against 0.5."""
    from scipy.stats import wilcoxon

    afc = tab.groupby(["model", "subject"]).afc.mean().unstack(0)
    out = {}
    for m in afc.columns:
        d = afc[m].dropna() - 0.5
        out[m] = {"afc_median": float(afc[m].median()), "n_above_chance": int((d > 0).sum()), "n": int(len(d)),
                  "p_one_sided": float(wilcoxon(d, alternative="greater").pvalue)}
    if {"overall", "interpretable"} <= set(afc.columns):
        out["interpretability_cost"] = float((afc["overall"] - afc["interpretable"]).median())
    return out
