"""Ensembles of trees for the classifiers of the emotional quadrant, their search spaces and a descriptive calibration.

- Models: Random Forest (``rf``), Extra Trees (``et``), XGBoost (``xgb``), CatBoost (``cat``) and histogram-based
  gradient boosting (``hgb``); elastic net and LightGBM are in :func:`crossstim.bcmi.classifiers.core.make`. Balanced
  class weights for all (XGBoost: balanced sample weights), fixed ``random_state``, one thread per process.
- ``device = "cuda"`` in the parameters: XGBoost ``device="cuda"``, CatBoost ``task_type="GPU"``.
- Descriptive calibration fitted on the out-of-fold probabilities of the inner folds.
"""

from __future__ import annotations

import warnings

import numpy as np

EPS = 1e-6
GPU_RAM_PART = 0.15  # CatBoost GPU: share of the 32 GB per process (several GPU workers)
FALLBACKS = [0]  # CatBoost fits repeated without sampling in this process


class _XGBBalanced:
    """XGBoost with labels encoded 0..K-1 and balanced sample weights (as ``class_weight='balanced'``)."""

    def __init__(self, **kw) -> None:
        self.kw = kw

    def fit(self, X: np.ndarray, y: np.ndarray) -> _XGBBalanced:
        from sklearn.utils.class_weight import compute_sample_weight
        from xgboost import XGBClassifier

        self.classes_, yi = np.unique(y, return_inverse=True)
        obj = "multi:softprob" if len(self.classes_) > 2 else "binary:logistic"
        self.m = XGBClassifier(objective=obj, **self.kw)
        self.m.fit(X, yi, sample_weight=compute_sample_weight("balanced", yi))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(X)


class _CatFallback:
    """CatBoost; if the Bernoulli sampling leaves too few units (little training data), the same fit is repeated
    without sampling (``bootstrap_type="No"``) and recorded in ``fallback``.
    """

    def __init__(self, **kw) -> None:
        self.kw = kw
        self.fallback = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> _CatFallback:
        from catboost import CatBoostClassifier, CatBoostError

        try:
            self.m = CatBoostClassifier(**self.kw).fit(X, y)
        except CatBoostError as e:
            if "Too few sampling units" not in str(e):
                raise RuntimeError(f"CatBoostError: {e}") from None
            kw = {k: v for k, v in self.kw.items() if k not in ("bootstrap_type", "subsample")}
            self.m = CatBoostClassifier(bootstrap_type="No", **kw).fit(X, y)
            self.fallback = True
            FALLBACKS[0] += 1
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(X)


def make(model: str, p: dict, n_classes: int, seed: int):
    dev = p.get("device", "cpu")
    if model in ("rf", "et"):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

        kw = {"n_estimators": p["n_estimators"], "max_features": p["max_features"], "min_samples_leaf": p["min_samples_leaf"],
              "class_weight": "balanced", "n_jobs": 1, "random_state": seed}
        if model == "rf":
            return RandomForestClassifier(max_samples=p["max_samples"], **kw)
        return ExtraTreesClassifier(bootstrap=False, **kw)
    if model == "xgb":
        return _XGBBalanced(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                            min_child_weight=p["min_child_weight"], subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                            reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"], tree_method="hist", max_bin=256, device=dev,
                            n_jobs=1, random_state=seed, verbosity=0)
    if model == "cat":
        kw = {"task_type": "GPU", "devices": "0", "gpu_ram_part": GPU_RAM_PART} if dev == "cuda" else {"task_type": "CPU"}
        return _CatFallback(iterations=p["iterations"], learning_rate=p["learning_rate"], depth=p["depth"], l2_leaf_reg=p["l2_leaf_reg"],
                                  random_strength=p["random_strength"], bootstrap_type="Bernoulli", subsample=p["subsample"], border_count=254,
                                  auto_class_weights="Balanced", loss_function="MultiClass" if n_classes > 2 else "Logloss",
                                  random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, **kw)
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=p["max_iter"], learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                                              min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
                                              max_features=p["max_features"], early_stopping=False, class_weight="balanced",
                                              random_state=seed)
    raise ValueError(model)


def space(trial, model: str) -> dict:
    """Search spaces of the ensembles of trees (without ``k``, which is shared with the other models)."""
    f, i = trial.suggest_float, trial.suggest_int
    if model in ("rf", "et"):
        p = {"n_estimators": i("n_estimators", 100, 400, log=True), "max_features": f("max_features", 0.05, 0.5, log=True),
             "min_samples_leaf": i("min_samples_leaf", 1, 50, log=True)}
        if model == "rf":
            p["max_samples"] = f("max_samples", 0.5, 1.0)
        return p
    if model == "xgb":
        return {"n_estimators": i("n_estimators", 50, 500, log=True), "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "max_depth": i("max_depth", 2, 10), "min_child_weight": f("min_child_weight", 0.1, 20.0, log=True),
                "subsample": f("subsample", 0.5, 1.0), "colsample_bytree": f("colsample_bytree", 0.05, 1.0),
                "reg_alpha": f("reg_alpha", 1e-3, 10.0, log=True), "reg_lambda": f("reg_lambda", 1e-3, 30.0, log=True)}
    if model == "cat":
        return {"iterations": i("iterations", 50, 500, log=True), "learning_rate": f("learning_rate", 0.01, 0.3, log=True), "depth": i("depth", 2, 8),
                "l2_leaf_reg": f("l2_leaf_reg", 1.0, 30.0, log=True), "random_strength": f("random_strength", 0.01, 10.0, log=True),
                "subsample": f("subsample", 0.5, 1.0)}
    if model == "hgb":
        return {"max_iter": i("max_iter", 50, 500, log=True), "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "max_leaf_nodes": i("max_leaf_nodes", 4, 64), "min_samples_leaf": i("min_samples_leaf", 5, 100),
                "l2_regularization": f("l2_regularization", 1e-3, 30.0, log=True), "max_features": f("max_features", 0.05, 1.0)}
    raise ValueError(model)


def _norm(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, EPS, None)
    return P / P.sum(1, keepdims=True)


def fit_calibrators(P: np.ndarray, y: np.ndarray, classes: np.ndarray):
    """Multinomial Platt scaling and per-class isotonic regression fitted on (P, y) of the inner folds; ``None`` with a single class."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    m = np.isfinite(P).all(1)
    P, y = P[m], y[m]
    if len(np.unique(y)) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        platt = LogisticRegression(C=1.0, max_iter=1000).fit(np.log(np.clip(P, EPS, 1)), y)
    iso = [IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(P[:, j], (y == c).astype(float)) for j, c in enumerate(classes)]
    return platt, iso


def apply_calibrators(cal, P: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Platt, isotonic) on the probabilities ``P``; without calibrators ``P`` is returned unchanged."""
    if cal is None:
        return P.copy(), P.copy()
    platt, iso = cal
    Pp = np.full_like(P, EPS)
    q = platt.predict_proba(np.log(np.clip(P, EPS, 1)))
    for j, c in enumerate(platt.classes_):
        Pp[:, np.searchsorted(classes, c)] = q[:, j]
    Pi = np.column_stack([r.predict(P[:, j]) for j, r in enumerate(iso)])
    return _norm(Pp), _norm(Pi)


def reliability(P: np.ndarray, y: np.ndarray, classes: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, float]:
    """Reliability diagram on the predicted class (equal bins of confidence): rows (bin, n, mean confidence,
    accuracy) and ECE.
    """
    conf = P.max(1)
    hit = (classes[P.argmax(1)] == y).astype(float)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = [(k, (b == k).sum(), conf[b == k].mean(), hit[b == k].mean()) for k in range(n_bins) if (b == k).any()]
    R = np.array(rows, float)
    ece = float((R[:, 1] * np.abs(R[:, 2] - R[:, 3])).sum() / len(conf))
    return R, ece
