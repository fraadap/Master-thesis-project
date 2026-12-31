"""Configurations of the FACED benchmark.

The hyperparameters selected by Optuna on the validation set override the defaults given here; they are
read from the state of the current session or from ``crossstim/faced/hpo_best``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .. import runtime
from .config import ExpConfig

HPO_BEST_DIR = Path(__file__).resolve().parents[1] / "hpo_best"

# Official CBraMod recipe (finetune_main.py of the authors).
_CBRAMOD_OFFICIAL = {
    "epochs": 50, "batch_size": 64, "lr": 1e-4, "weight_decay": 5e-2, "clip_grad": 1.0, "dropout": 0.1,
    "head": "all_patch_reps", "label_smoothing": 0.1, "multi_lr": True, "class_weighted": False,
    "select_metric": "kappa_pooled", "patience": 0, "scheduler": "cosine_step",
}
# LoRA variant of CBraMod (defaults before the hyperparameter search).
_LORA = {
    "epochs": 50, "batch_size": 64, "lora_rank": 2, "lora_alpha": 2, "lora_dropout": 0.0,
    "lr_head": 1e-3, "lr_lora": 5e-4, "lr": 5e-4, "weight_decay": 1e-2, "label_smoothing": 0.1,
    "warmup_head_epochs": 5, "head": "all_patch_reps", "dropout": 0.1, "patience": 10, "clip_grad": 1.0,
}
# Two-phase recipe of CBraMod with the configuration selected on the validation set (mean over three seeds).
_TWOPHASE = {"head": "flat_official", "lp_epochs": 3, "ft_epochs": 50, "lr_head_lp": 0.0009335728137150592,
             "lr_backbone_ft": 6.487080536900984e-05, "lr_head_ft": 0.0009328763170970731, "warmup_frac": 0.05,
             "label_smoothing": 0.1, "dropout": 0.11238872478693124, "weight_decay": 0.05, "batch_size": 64,
             "clip_grad_ft": 1.0, "patience": 10, "select_metric": "ba_subject_mean"}
# Official REVE recipe (dt.py and faced.yaml, commit 06a7059a), as in the official code: dropout 0 and no
# gradient scaler. The variant selected on the validation set is applied by ``recipe_patch``.
_REVE_OFFICIAL = {"training_mode": "lp+ft", "lp_epochs": 20, "ft_epochs": 200, "lp_warmup_epochs": 3,
                  "ft_warmup_epochs": 5, "lr_lp": 5e-3, "lr_ft": 1e-4, "batch_size": 64, "micro_batch": 32,
                  "patience": 10, "plateau_patience": 6, "plateau_factor": 0.5, "mixup": True, "clip_grad": 2.0,
                  "weight_decay": 0.01, "betas": (0.92, 0.999), "eps": 1e-9, "dropout_lp": 0.0,
                  "dropout_ft": 0.0, "grad_scaler": False, "input_scale": 0.001,
                  "select_metric": "ba_pooled", "plateau_metric": "acc_pooled"}
# TSception before the hyperparameter search.
_TSC = {"epochs": 50, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-2, "dropout": 0.5, "num_T": 15,
        "num_S": 15, "hidden": 32, "label_smoothing": 0.1, "patience": 10}
# EEGNet with the original methodology (Lawhern et al., 2018): F1 = 8, D = 2, F2 = 16, temporal kernel of
# fs / 2 and separable kernel of fs / 8, dropout 0.25 (cross-subject), max-norm constraints, Adam without
# weight decay, batches of 64, no label smoothing or class weights, best validation epoch.
_LAWHERN = {"F1": 8, "D": 2, "dropout": 0.25, "max_norm": True, "epochs": 200, "batch_size": 64, "lr": 1e-3,
            "weight_decay": 0.0, "label_smoothing": 0.0, "class_weighted": False, "scheduler": "constant",
            "clip_grad": 0.0, "select_metric": "ba_subject_mean", "patience": 50}
# TSception with the original methodology (Ding et al., IEEE TAC 2022; deepBrains/TSception): 15 temporal and
# 15 spatial kernels, hidden layer of 32 units, dropout 0.5, Adam with constant learning rate 1e-3 and no
# weight decay, batches of 64, label smoothing 0.1; same epoch budget as the original EEGNet.
_TSC_DING = {"num_T": 15, "num_S": 15, "hidden": 32, "dropout": 0.5, "epochs": 200, "batch_size": 64, "lr": 1e-3,
             "weight_decay": 0.0, "label_smoothing": 0.1, "class_weighted": False, "scheduler": "constant",
             "clip_grad": 0.0, "select_metric": "ba_subject_mean", "patience": 50}
# EEGNet before the hyperparameter search.
_EEGNET = {"epochs": 50, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.5, "F1": 8, "D": 2,
           "label_smoothing": 0.1, "patience": 10}
_CLF = {"clf": ["lr", "svm"]}   # logistic regression or linear SVM, chosen on the validation set


def _all() -> dict[str, ExpConfig]:
    C = ExpConfig
    cfgs = [
        C("const_majority", "const", notes="majority class of the training set"),
        # --- classical features
        C("de_asym_lr", "features", "lr", window_s=10, features="de_asym", hparams=dict(_CLF),
          notes="DE + DASM + RASM"),
        C("de_asym_lr_zsub", "features", "lr", window_s=10, features="de_asym", feature_zsub=True,
          hparams=dict(_CLF), notes="DE + DASM + RASM with per-subject standardization"),
        C("de_asym_lr_zsub_w4", "features", "lr", window_s=4, features="de_asym", feature_zsub=True,
          hparams=dict(_CLF), notes="as de_asym_lr_zsub, windows of 4 s"),
        C("de_asym_lr_zsub_w2", "features", "lr", window_s=2, features="de_asym", feature_zsub=True,
          hparams=dict(_CLF), notes="as de_asym_lr_zsub, windows of 2 s"),
        # --- EEGNet
        C("eegnet_ea", "neural", "eegnet", window_s=4, overlap_train=0.5, align="ea", hparams=dict(_EEGNET),
          hpo_study="eegnet_ea", notes="tuned configuration"),
        C("eegnet_lawhern", "neural", "eegnet", window_s=10, align="none", hparams=dict(_LAWHERN),
          notes="original methodology, without alignment"),
        C("eegnet_lawhern_ea", "neural", "eegnet", window_s=10, align="ea", hparams=dict(_LAWHERN),
          notes="original methodology with Euclidean alignment"),
        C("eegnet_lawhern_ea_w4", "neural", "eegnet", window_s=4, align="ea", hparams=dict(_LAWHERN),
          notes="as eegnet_lawhern_ea, windows of 4 s"),
        # --- TSception (28 channels in hemispheric order)
        C("tsception_ea", "neural", "tsception", window_s=4, overlap_train=0.5, align="ea",
          channel_layout="hemispheric", hparams=dict(_TSC), hpo_study="tsception_ea", tta_bnalpha=True,
          notes="tuned configuration; also evaluated with per-subject batch normalization statistics"),
        C("tsception_noalign", "neural", "tsception", window_s=4, overlap_train=0.5, align="none",
          channel_layout="hemispheric", hparams=dict(_TSC), hpo_study="tsception_ea",
          notes="tuned configuration without alignment"),
        C("tsception_ding_ea", "neural", "tsception", window_s=10, align="ea", channel_layout="hemispheric",
          hparams=dict(_TSC_DING), notes="original methodology with Euclidean alignment"),
        C("tsception_ding_ea_w4", "neural", "tsception", window_s=4, align="ea", channel_layout="hemispheric",
          hparams=dict(_TSC_DING), notes="as tsception_ding_ea, windows of 4 s"),
        C("tsception_ding_ea_w2", "neural", "tsception", window_s=2, align="ea", channel_layout="hemispheric",
          hparams=dict(_TSC_DING), notes="as tsception_ding_ea, windows of 2 s"),
        # --- CBraMod
        C("cbramod_ft_official", "neural", "cbramod", window_s=10, pretrained=True, recipe="cbramod_official",
          hparams=dict(_CBRAMOD_OFFICIAL), notes="official fine-tuning recipe"),
        C("cbramod_ft_official_w4", "neural", "cbramod", window_s=4, pretrained=True, recipe="cbramod_official",
          hparams=dict(_CBRAMOD_OFFICIAL), notes="as cbramod_ft_official, windows of 4 s"),
        C("cbramod_scratch_ft", "neural", "cbramod", window_s=10, pretrained=False, recipe="cbramod_official",
          hparams=dict(_CBRAMOD_OFFICIAL), notes="random initialization, official recipe"),
        C("cbramod_scratch_ft_warmup", "neural", "cbramod", window_s=10, pretrained=False, recipe="cbramod_official",
          hparams={**_CBRAMOD_OFFICIAL, "lr_warmup_epochs": 3},
          notes="random initialization, official recipe with a linear warm-up of the learning rates (3 epochs)"),
        C("cbramod_ft_official_warmup", "neural", "cbramod", window_s=10, pretrained=True, recipe="cbramod_official",
          hparams={**_CBRAMOD_OFFICIAL, "lr_warmup_epochs": 3},
          notes="pretrained weights with the recipe of cbramod_scratch_ft_warmup"),
        C("cbramod_lora_r2", "neural", "cbramod", window_s=10, pretrained=True, hparams=dict(_LORA),
          hpo_study="cbramod_lora_r2", notes="LoRA, hyperparameters from Optuna"),
        C("cbramod_lora_r2_ea", "neural", "cbramod", window_s=10, pretrained=True, align="ea",
          align_rescale=True, hparams=dict(_LORA), hpo_study="cbramod_lora_r2", notes="LoRA with Euclidean alignment"),
        C("cbramod_lora_r2_zsub", "neural", "cbramod", window_s=10, pretrained=True, align="zscore",
          align_rescale=True, hparams=dict(_LORA), hpo_study="cbramod_lora_r2", notes="LoRA with per-subject z-score"),
        C("cbramod_twophase_pre", "neural", "cbramod", window_s=10, pretrained=True, recipe="twophase",
          hparams=dict(_TWOPHASE), notes="two-phase recipe: linear probing, then fine-tuning"),
        # --- REVE
        C("reve_base", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official",
          hparams=dict(_REVE_OFFICIAL), notes="REVE-Base, official recipe"),
        C("reve_recipe_official", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official",
          hparams=dict(_REVE_OFFICIAL), notes="recipe selection: the official code"),
        C("reve_recipe_gradscaler", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official",
          hparams={**_REVE_OFFICIAL, "grad_scaler": True}, notes="recipe selection: with the gradient scaler"),
        C("reve_recipe_yamldropout", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official",
          hparams={**_REVE_OFFICIAL, "dropout_lp": 0.05, "dropout_ft": 0.1},
          notes="recipe selection: with the dropout of the authors' configuration file"),
        C("reve_base_scratch", "neural", "reve", window_s=10, pretrained=False, recipe="reve_official",
          hparams=dict(_REVE_OFFICIAL), notes="random initialization"),
        C("reve_base_lora16", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official",
          hparams={**_REVE_OFFICIAL, "lora_rank": 16, "lora_alpha": 16, "training_mode": "lora"},
          notes="LoRA of rank 16 on the attention, trainable head"),
        C("reve_base_w4", "neural", "reve", window_s=4, pretrained=True, recipe="reve_official",
          hparams=dict(_REVE_OFFICIAL), notes="as reve_base, windows of 4 s"),
        C("reve_base_ea", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official", align="ea",
          align_rescale=True, hparams=dict(_REVE_OFFICIAL), notes="with Euclidean alignment"),
        C("reve_base_zsub", "neural", "reve", window_s=10, pretrained=True, recipe="reve_official", align="zscore",
          align_rescale=True, hparams=dict(_REVE_OFFICIAL), notes="with per-subject z-score"),
    ]
    return {c.name: c for c in cfgs}


REGISTRY = _all()


def get_config(name: str) -> ExpConfig:
    if name not in REGISTRY:
        raise KeyError(f"unknown configuration: {name}. Available: {sorted(REGISTRY)}")
    return copy.deepcopy(REGISTRY[name])


def find_hpo_best(study: str) -> Path | None:
    """Selected hyperparameters: current state, then states of earlier sessions, then the package copy."""
    local = runtime.state_dir() / "hpo_best" / f"{study}.json"
    if local.exists():
        return local
    for p in runtime.find_all(f"{study}.json"):
        if p.parent.name == "hpo_best":
            return p
    pkg = HPO_BEST_DIR / f"{study}.json"
    return pkg if pkg.exists() else None


def resolve_config(name: str, require_hpo: bool = False) -> tuple[ExpConfig, str]:
    """Configuration with the Optuna hyperparameters applied, when available, and the source of the
    hyperparameters."""
    from .hpo import apply_params
    cfg = get_config(name)
    if not cfg.hpo_study:
        return cfg, "registry"
    p = find_hpo_best(cfg.hpo_study)
    if p is None:
        if require_hpo:
            raise RuntimeError(f"Optuna hyperparameters '{cfg.hpo_study}' not found")
        print(f"[warning] {name}: no Optuna result '{cfg.hpo_study}', using the registry defaults")
        return cfg, "defaults"
    best = json.loads(p.read_text())
    cfg = apply_params(cfg, dict(best["params"]))
    return cfg, f"optuna:{cfg.hpo_study}:{best.get('n_complete', '?')}trials"


# ---------------------------------------------------------------- REVE recipe selection
# Three variants of the official REVE recipe are trained on the published split with seeds 42-44: the
# official code (dropout 0, no gradient scaler), the gradient scaler, and the dropout of the configuration
# file of the authors. A variant replaces the official one only if its mean validation balanced accuracy is
# higher by at least RECIPE_MARGIN; its hyperparameters are then applied to every REVE configuration.
RECIPE_STUDY = "reve_recipe"
RECIPE_DEFAULT = "reve_recipe_official"
RECIPE_VARIANTS = ("reve_recipe_yamldropout", "reve_recipe_gradscaler")
RECIPE_CONFIGS = ("reve_base", "reve_base_scratch", "reve_base_lora16", "reve_base_ea", "reve_base_zsub",
                  "reve_base_w4")
RECIPE_KEYS = ("grad_scaler", "dropout_lp", "dropout_ft")
RECIPE_MARGIN = 0.01


def recipe_choice() -> dict | None:
    """Selected REVE recipe: current state, otherwise the copy in ``hpo_best``."""
    p = runtime.state_dir() / "hpo_best" / f"{RECIPE_STUDY}.json"
    if not p.exists():
        p = HPO_BEST_DIR / f"{RECIPE_STUDY}.json"
    return json.loads(p.read_text()) if p.exists() else None


def recipe_patch(cfg: ExpConfig, hp_source: str) -> tuple[ExpConfig, str]:
    ch = recipe_choice()
    if cfg.name not in RECIPE_CONFIGS or not ch or ch.get("winner", RECIPE_DEFAULT) == RECIPE_DEFAULT:
        return cfg, hp_source
    cfg.hparams.update(ch["patch"])
    return cfg, f"{hp_source}+recipe:{ch['winner']}"
