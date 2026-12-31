"""Configuration of an experiment (a decoder with its preprocessing and training recipe)."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field


@dataclass
class ExpConfig:
    name: str
    family: str                     # "const" | "features" | "neural"
    model: str = ""                 # eegnet | tsception | cbramod | reve | lr
    window_s: float = 10.0
    overlap_train: float = 0.0      # overlap of the training windows only
    align: str = "none"             # none | ea | zscore  (per subject, without labels)
    align_rescale: bool = False     # bring the aligned signal back to the scale of the raw data
    features: str = ""              # de_asym
    feature_zsub: bool = False      # per-subject standardization of the features
    channel_layout: str = "all"     # all | hemispheric (TSception)
    pretrained: bool = False
    recipe: str = "default"         # default | cbramod_official | twophase | reve_official
    hparams: dict = field(default_factory=dict)
    hpo_study: str = ""             # Optuna study that provides the hyperparameters
    tta_bnalpha: bool = False       # also evaluate with per-subject batch normalization statistics
    notes: str = ""

    def hp(self, key, default=None):
        return self.hparams.get(key, default)

    def with_hparams(self, **kw) -> "ExpConfig":
        c = copy.deepcopy(self)
        c.hparams.update(kw)
        return c

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ExpConfig":
        return ExpConfig(**d)


# Default hyperparameters of the neural decoders, overridden by the registry and by Optuna.
TRAIN_DEFAULTS = {
    "epochs": 50,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "label_smoothing": 0.1,
    "class_weighted": True,
    "clip_grad": 1.0,
    "patience": 10,                 # early stopping on the validation subjects (0 = none)
    "select_metric": "ba_subject_mean",
    "scheduler": "cosine_step",     # cosine schedule per step with eta_min = 1e-6, as in CBraMod
    "multi_lr": False,
    "warmup_head_epochs": 0,        # first epochs with only the head trainable (LoRA)
    "amp": True,
}
