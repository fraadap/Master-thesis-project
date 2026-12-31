"""Decoders of the FACED benchmark and their construction from a configuration."""
from __future__ import annotations

import torch.nn as nn


def build_model(cfg, n_channels: int, n_samples: int, n_classes: int, fs: int = 200, pretrained_path=None,
                channel_names=None, synthetic: bool = False, log=print) -> nn.Module:
    """Build the network of a configuration. ``pretrained_path`` is the CBraMod checkpoint; the REVE weights
    are found by :mod:`crossstim.faced.models.reve.weights`."""
    m = cfg.model
    if m == "eegnet":
        from .eegnet import EEGNet
        return EEGNet(n_channels, n_samples, n_classes, fs, F1=cfg.hp("F1", 8), D=cfg.hp("D", 2),
                      dropout=cfg.hp("dropout", 0.5), max_norm=bool(cfg.hp("max_norm", False)))
    if m == "tsception":
        from .tsception import TSception
        return TSception(n_channels, n_samples, n_classes, fs, num_T=cfg.hp("num_T", 15),
                         num_S=cfg.hp("num_S", 15), hidden=cfg.hp("hidden", 32), dropout=cfg.hp("dropout", 0.5))
    if m == "cbramod":
        from .cbramod import CBraModClassifier
        model = CBraModClassifier(n_channels, n_samples, n_classes, head=cfg.hp("head", "all_patch_reps"),
                                  dropout=cfg.hp("dropout", 0.1),
                                  pretrained_path=pretrained_path if cfg.pretrained else None,
                                  n_layer=cfg.hp("n_layer", 12))
        if cfg.hp("lora_rank", 0):
            from .lora import apply_lora, mark_trainable_lora
            apply_lora(model, rank=cfg.hp("lora_rank"), alpha=cfg.hp("lora_alpha", None),
                       dropout=cfg.hp("lora_dropout", 0.0))
            mark_trainable_lora(model)
        return model
    if m == "reve":
        from .reve import build_reve
        return build_reve(cfg, n_channels, n_samples, n_classes, channel_names, synthetic=synthetic, log=log)
    raise ValueError(m)
