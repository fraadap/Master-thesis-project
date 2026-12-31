"""CBraMod (Wang et al., ICLR 2025): vendored backbone, classification heads and loader of the weights.

The official head reproduces ``models/model_for_faced.py`` of the authors without einops
(``Rearrange('b c s d -> b (c s d)')`` is ``reshape(b, -1)`` on a contiguous tensor).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from .cbramod import CBraMod

PATCH = 200  # samples per patch (1 s at 200 Hz)


class CBraModClassifier(nn.Module):
    """CBraMod backbone with one of three heads:

    - ``all_patch_reps`` (also called ``flat_official``): the official head on all patch representations,
      Flatten -> Linear(C*S*D, S*D) -> ELU -> Dropout -> Linear(S*D, D) -> ELU -> Dropout -> Linear(D, K);
    - ``pooled_mlp``: mean over the patches of each channel, then a small MLP (an option of the
      hyperparameter search of the LoRA variant).
    """

    def __init__(self, n_channels: int, n_samples: int, n_classes: int, head: str = "all_patch_reps",
                 dropout: float = 0.1, pretrained_path: str | Path | None = None, n_layer: int = 12):
        super().__init__()
        assert n_samples % PATCH == 0, f"the window must be a multiple of {PATCH} samples"
        self.n_patches = n_samples // PATCH
        self.backbone = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800,
                                seq_len=30, n_layer=n_layer, nhead=8)
        self.pretrained_info = None
        if pretrained_path is not None:
            self.pretrained_info = load_pretrained(self.backbone, pretrained_path)
        self.backbone.proj_out = nn.Identity()
        C, S, D = n_channels, self.n_patches, 200
        if head in ("all_patch_reps", "flat_official"):
            self.classifier = nn.Sequential(
                nn.Flatten(1), nn.Linear(C * S * D, S * D), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(S * D, D), nn.ELU(), nn.Dropout(dropout), nn.Linear(D, n_classes))
        elif head == "pooled_mlp":
            self.classifier = _PooledMLPHead(C, D, n_classes, dropout)
        else:
            raise ValueError(head)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        return self.backbone(x.reshape(B, C, T // PATCH, PATCH))      # (B, C, S, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _PooledMLPHead(nn.Module):
    def __init__(self, C, D, n_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(1), nn.Linear(C * D, 256), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(256, n_classes))

    def forward(self, f):
        return self.net(f.mean(dim=2))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pretrained(backbone: nn.Module, path) -> dict:
    """Load the pretrained weights with ``strict=True``. Accepts the official state dict
    (``pretrained_weights.pth``) and the usual wrappers (``state_dict``, ``model``, ``module.`` prefixes)."""
    path = Path(path)
    assert path.exists(), f"CBraMod weights not found: {path}"
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("state_dict", "model", "model_state_dict"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    for pref in ("module.", "backbone.", "model."):
        if all(k.startswith(pref) for k in sd):
            sd = {k[len(pref):]: v for k, v in sd.items()}
    own = backbone.state_dict()
    missing = sorted(set(own) - set(sd))
    unexpected = sorted(set(sd) - set(own))
    if missing or unexpected:
        raise RuntimeError(
            "The weights do not match the official CBraMod backbone.\n"
            f"missing ({len(missing)}): {missing[:10]}\nunexpected ({len(unexpected)}): {unexpected[:10]}\n"
            "Use the weights of the official repository (huggingface.co/weighting666/CBraMod, "
            "pretrained_weights.pth), not the braindecode re-hosting.")
    backbone.load_state_dict(sd, strict=True)
    return {"path": str(path), "sha256": sha256(path), "n_tensors": len(sd)}
