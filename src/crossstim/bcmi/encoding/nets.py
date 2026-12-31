"""Multilayer perceptron for the encoding of the interpretable parameters (one network per patch).

Full-batch training with AdamW, deterministic, early stopping on the inner validation (patience 100, at most 2 000
epochs); the final fit uses the mean of the best epochs of the inner folds. Hyperparameters by Optuna TPE (30 seeded
trials) with the mean validation MSE over three inner folds by piece as objective.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from crossstim.bcmi.encoding.metrics import inner_audio_folds

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_TRIALS = 30
PATIENCE, MAX_EPOCHS = 100, 2000


def deterministic() -> None:
    """Deterministic algorithms and no TF32 for reproducible training."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    for f in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        getattr(torch.backends.cuda, f)(False)  # math attention: deterministic


def _mlp(d_in: int, width: int, n_layers: int, dropout: float) -> list[nn.Module]:
    mods, d = [], d_in
    for _ in range(n_layers):
        mods += [nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout)]
        d = width
    return mods


class MLP(nn.Module):
    """MLP with an optional embedding of the participant (``d_s`` > 0); ``d_out`` outputs."""

    def __init__(self, d_in, n_subj, d_s, width, n_layers, d_out, dropout):
        super().__init__()
        self.emb = nn.Embedding(n_subj, d_s) if d_s else None
        self.trunk = nn.Sequential(*_mlp(d_in + d_s, width, n_layers, dropout))
        self.head = nn.Linear(width, d_out)

    def features(self, x, s):
        if self.emb is not None:
            x = torch.cat([x, self.emb(s)], dim=1)
        return self.trunk(x)

    def forward(self, x, s):
        return self.head(self.features(x, s))


class FiLMMLP(nn.Module):
    """Every hidden layer modulated by (1 + gamma(s)) * h + beta(s)."""

    def __init__(self, d_in, n_subj, d_s, width, n_layers, d_out, dropout):
        super().__init__()
        self.emb = nn.Embedding(n_subj, d_s)
        self.lins = nn.ModuleList([nn.Linear(d_in if i == 0 else width, width) for i in range(n_layers)])
        self.films = nn.ModuleList([nn.Linear(d_s, 2 * width) for _ in range(n_layers)])
        for f in self.films:
            nn.init.zeros_(f.weight)
            nn.init.zeros_(f.bias)
        self.drop, self.act = nn.Dropout(dropout), nn.GELU()
        self.head = nn.Linear(width, d_out)

    def forward(self, x, s):
        e = self.emb(s)
        for lin, film in zip(self.lins, self.films, strict=True):
            g, b = film(e).chunk(2, dim=1)
            x = self.drop(self.act((1 + g) * lin(x) + b))
        return self.head(x)


def _loss(pred, y, kind):
    if kind == "cos":
        return (1 - nn.functional.cosine_similarity(pred, y, dim=1)).mean()
    return ((pred - y) ** 2).mean()


def train(model, X, S, Y, lr, wd, Xv=None, Sv=None, Yv=None, epochs=None, loss="mse", params=None):
    """Full-batch training. With validation data: early stopping, returns (best epoch, validation loss) and leaves the
    best weights in the model; without: ``epochs`` epochs.
    """
    opt = torch.optim.AdamW([p for p in (params or model.parameters()) if p.requires_grad], lr=lr, weight_decay=wd)
    best, best_ep, best_state, wait = np.inf, 0, None, 0
    n_ep = epochs if Xv is None else MAX_EPOCHS
    for ep in range(1, n_ep + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        _loss(model(X, S), Y, loss).backward()
        opt.step()
        if Xv is None:
            continue
        model.eval()
        with torch.no_grad():
            v = float(_loss(model(Xv, Sv), Yv, loss))
        if v < best - 1e-7:
            best, best_ep, wait = v, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return best_ep, best


def _build(
    params: dict, d_in: int, n_subj: int, d_out: int, with_subject: bool
) -> torch.nn.Module:
    if with_subject and params["mode"] == "film":
        return FiLMMLP(d_in, n_subj, params["d_s"], params["width"], params["n_layers"], d_out, params["dropout"])
    d_s = params["d_s"] if with_subject else 0
    return MLP(
        d_in, n_subj, d_s, params["width"], params["n_layers"], d_out, params["dropout"]
    )


def _space(trial, with_subject: bool) -> dict:
    p = {"n_layers": trial.suggest_int("n_layers", 1, 3), "width": trial.suggest_categorical("width", [32, 64, 128, 256]),
         "dropout": trial.suggest_float("dropout", 0.0, 0.5), "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
         "wd": trial.suggest_float("wd", 1e-6, 1e-2, log=True)}
    if with_subject:
        p["mode"] = trial.suggest_categorical("mode", ["concat", "film"])
        p["d_s"] = trial.suggest_categorical("d_s", [4, 8, 16])
    return p


def fit_predict_net(F_tr: torch.Tensor, T_tr: torch.Tensor, S_tr: np.ndarray, audio_tr: np.ndarray, F_te: torch.Tensor,
                    S_te: np.ndarray, n_subj: int, with_subject: bool, seed: int,
                    n_trials: int = N_TRIALS, timeout: float | None = None) -> tuple[torch.Tensor, dict]:
    """``F (n, K, p)``, ``T (n, K, q)``, ``S`` participant codes per presentation."""
    import optuna

    deterministic()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dev = F_tr.device
    p, q, K = F_tr.shape[-1], T_tr.shape[-1], F_tr.shape[1]
    def flat(A: torch.Tensor) -> torch.Tensor:
        return A.reshape(-1, A.shape[-1]).float()

    def subj(S: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.repeat(S, K), device=dev, dtype=torch.long)

    folds = inner_audio_folds(audio_tr, 3, seed)

    def objective(trial):
        prm = _space(trial, with_subject)
        losses, eps = [], []
        for k, (a, b) in enumerate(folds):
            torch.manual_seed(seed * 100 + k)
            m = _build(prm, p, n_subj, q, with_subject).to(dev)
            ta, tb = torch.as_tensor(a, device=dev), torch.as_tensor(b, device=dev)
            ep, v = train(m, flat(F_tr[ta]), subj(S_tr[a]), flat(T_tr[ta]), prm["lr"], prm["wd"],
                          Xv=flat(F_tr[tb]), Sv=subj(S_tr[b]), Yv=flat(T_tr[tb]))
            losses.append(v)
            eps.append(ep)
        trial.set_user_attr("epochs", float(np.mean(eps)))
        return float(np.mean(losses))

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    best = {**study.best_params}
    epochs = max(1, int(round(study.best_trial.user_attrs["epochs"])))
    prm = {**best}
    torch.manual_seed(seed)
    m = _build(prm, p, n_subj, q, with_subject).to(dev)
    train(m, flat(F_tr), subj(S_tr), flat(T_tr), prm["lr"], prm["wd"], epochs=epochs)
    with torch.no_grad():
        pred = m(flat(F_te), subj(S_te)).double().reshape(F_te.shape[0], K, q)
    return pred, {
        "params": best,
        "epochs": epochs,
        "inner_mse": float(study.best_value),
        "n_trials_complete": len(study.trials),
    }
