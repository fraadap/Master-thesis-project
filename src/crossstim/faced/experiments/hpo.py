"""Hyperparameter search with Optuna: multivariate TPE sampler and Hyperband pruning on the epochs, with a
resumable SQLite storage.

The objective is the balanced accuracy averaged over the validation subjects of the published split
(subjects 81-100). The test subjects (101-123) are never loaded during the search.
"""
from __future__ import annotations

import copy
import shutil
import time

import numpy as np

from .. import runtime
from .config import TRAIN_DEFAULTS
from .jobs import Job
from .registry import get_config

N_TRIALS = {"tsception_ea": 60, "eegnet_ea": 40, "cbramod_lora_r2": 30}
# study -> base configuration
STUDY_CONFIG = {"tsception_ea": "tsception_ea", "eegnet_ea": "eegnet_ea", "cbramod_lora_r2": "cbramod_lora_r2"}
CFG_FIELDS = {"window_s"}


def sample(study: str, trial) -> dict:
    if study == "tsception_ea":
        return {
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
            "dropout": trial.suggest_float("dropout", 0.1, 0.6),
            "num_T": trial.suggest_categorical("num_T", [9, 15, 21]),
            "num_S": trial.suggest_categorical("num_S", [6, 9, 15]),
            "window_s": trial.suggest_categorical("window_s", [2, 4, 6]),
            "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.1, 0.2]),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }
    if study == "eegnet_ea":
        return {
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
            "dropout": trial.suggest_float("dropout", 0.1, 0.6),
            "F1": trial.suggest_categorical("F1", [8, 16]),
            "D": trial.suggest_categorical("D", [2, 4]),
            "window_s": trial.suggest_categorical("window_s", [2, 4]),
        }
    if study == "cbramod_lora_r2":
        return {
            "lr_head": trial.suggest_float("lr_head", 3e-4, 3e-3, log=True),
            "lr_lora": trial.suggest_float("lr_lora", 1e-4, 2e-3, log=True),
            "lora_rank": trial.suggest_categorical("lora_rank", [1, 2, 4, 8]),
            "lora_dropout": trial.suggest_float("lora_dropout", 0.0, 0.3),
            "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1e-1, log=True),
            "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.1, 0.2]),
            "warmup_head_epochs": trial.suggest_categorical("warmup_head_epochs", [0, 3, 5]),
            # the official head has about 128M parameters; the pooled head makes LoRA much lighter
            "head": trial.suggest_categorical("head", ["all_patch_reps", "pooled_mlp"]),
        }
    raise KeyError(study)


def apply_params(cfg, params: dict):
    cfg = copy.deepcopy(cfg)
    for k, v in params.items():
        if k in CFG_FIELDS:
            setattr(cfg, k, v)
        else:
            cfg.hparams[k] = v
    if "lora_rank" in params:
        cfg.hparams["lora_alpha"] = params["lora_rank"]
    return cfg


def storage_path(study: str):
    p = runtime.state_dir() / "optuna" / f"{study}.db"
    if not p.exists():
        for cand in runtime.find_all(f"{study}.db"):
            shutil.copy2(cand, p)
            print(f"[optuna] resuming the study from {cand}")
            break
    return p


def _storage(study: str):
    import optuna
    url = f"sqlite:///{storage_path(study)}"
    return optuna.storages.RDBStorage(url, engine_kwargs={"connect_args": {"timeout": 120}})


def fail_stale_trials() -> None:
    """Called at start-up, before the workers: trials left RUNNING by an interrupted session become FAIL."""
    try:
        import optuna
    except ImportError:
        return
    for db in (runtime.state_dir() / "optuna").glob("*.db"):
        st = optuna.storages.RDBStorage(f"sqlite:///{db}")
        for s in optuna.get_all_study_summaries(st):
            study = optuna.load_study(study_name=s.study_name, storage=st)
            for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
                st.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
                print(f"[optuna] {s.study_name}: trial {t.number} interrupted -> FAIL")


def n_finished(study) -> int:
    import optuna
    S = optuna.trial.TrialState
    return len(study.get_trials(deepcopy=False, states=(S.COMPLETE, S.PRUNED)))


def write_best(study, name: str) -> dict:
    import optuna
    S = optuna.trial.TrialState
    comp = study.get_trials(deepcopy=False, states=(S.COMPLETE,))
    if not comp:
        return {}
    best = study.best_trial
    out = {"study": name, "params": best.params, "value": best.value, "trial": best.number,
           "n_complete": len(comp), "n_pruned": len(study.get_trials(deepcopy=False, states=(S.PRUNED,))),
           "best_epoch": best.user_attrs.get("best_epoch")}
    runtime.write_json(runtime.state_dir() / "hpo_best" / f"{name}.json", out)
    return out


def run_hpo_job(job: Job, ctx) -> str:
    import optuna

    from ..training.loop import fit
    from .runner import build_banks, make_model, prepare
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    name = job.config
    n_target = job.n_trials or N_TRIALS[name]
    base = get_config(STUDY_CONFIG[name])
    sampler = optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=10,
                                         seed=1000 * (job.seed + 1) + job.shard)
    pruner = optuna.pruners.HyperbandPruner(min_resource=5, max_resource=50, reduction_factor=3)
    study = optuna.create_study(study_name=name, storage=_storage(name), direction="maximize",
                                sampler=sampler, pruner=pruner, load_if_exists=True)
    hpo_job = Job("train", base.name, "split_fm", 0, job.seed, overrides=dict(job.overrides))
    trial_minutes = []

    def objective(trial):
        params = sample(name, trial)
        cfg = apply_params(base, params)
        hp = {**TRAIN_DEFAULTS, **cfg.hparams, **job.overrides.get("hparams", {})}
        jd = prepare(hpo_job, ctx, cfg)
        assert not set(jd.split.test_subjects) & set(jd.split.val_subjects)
        win_len = int(round(cfg.window_s * ctx.adapter.fs))
        banks = build_banks(hpo_job, ctx, jd, win_len, need_train=True, need_test=False)  # test never loaded
        import torch
        torch.manual_seed(trial.number)
        model = make_model(ctx, cfg, len(jd.channels), win_len, jd.n_classes, jd.channel_names)
        t0 = time.time()
        res = fit(model, hp, cfg.recipe, banks["train"], banks["val"], jd.n_classes, ctx.device,
                  seed=trial.number, trial=trial, guard=ctx.guard, log=lambda m: None)
        trial_minutes.append((time.time() - t0) / 60)
        trial.set_user_attr("best_epoch", res["best_epoch"])
        trial.set_user_attr("minutes", trial_minutes[-1])
        ctx.log(f"  [optuna {name}] trial {trial.number}: {res['status']} val BA {res['best_score']:.4f} "
                f"({trial_minutes[-1]:.1f} min) {params}")
        if res["status"] == "pruned":
            raise optuna.TrialPruned()
        if res["status"] == "interrupted":
            raise RuntimeError("interrupted by the time guard")
        return res["best_score"]

    status = "completed"
    while n_finished(study) < n_target:
        est = np.median(trial_minutes) if trial_minutes else job.est_min
        if ctx.guard is not None and not ctx.guard.can_start(est or 0):
            status = "interrupted"
            break
        try:
            study.optimize(objective, n_trials=1, catch=())
        except RuntimeError as e:
            if "interrupted" in str(e):
                status = "interrupted"
                break
            raise
    best = write_best(study, name)
    ctx.log(f"[optuna {name}] finished trials {n_finished(study)}/{n_target}; best: {best.get('value')} "
            f"{best.get('params')}")
    return status
