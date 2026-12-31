"""REVE-Base in the FACED pipeline: vendored model (``model.py``) and weights downloaded at run time
(``weights.py``).

Channel order. The official REVE code (``configs/task/faced.yaml``), like the CBraMod code it derives
from, names the last two rows of the FACED arrays ['A2', 'A1'], while :mod:`crossstim.faced.meta` calls them
['A1', 'A2']. For REVE the order matters, because the 3D positions enter the model, so the order of the
REVE code is used; the mapping from the names of this package to the REVE names is ``REVE_NAME``.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ... import meta as FM
from .model import REVE_BASE, ReveClassifier, apply_reve_lora

_POS_FILE = Path(__file__).with_name("positions_faced.json")
# Channel index in the FACED arrays -> name in the REVE code (faced.yaml, electrodes).
REVE_ELECTRODES = ['FP1', 'FP2', 'FZ', 'F3', 'F4', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'CZ', 'C3', 'C4', 'T3',
                   'T4', 'CP1', 'CP2', 'CP5', 'CP6', 'PZ', 'P3', 'P4', 'T5', 'T6', 'PO3', 'PO4', 'OZ', 'O1', 'O2',
                   'A2', 'A1']
assert len(FM.CHANNELS) == len(REVE_ELECTRODES)
REVE_NAME = dict(zip(FM.CHANNELS, REVE_ELECTRODES))


def positions_for(channel_names) -> torch.Tensor:
    """3D positions (meters) of the channels of a job, copied from ``positions.json`` of the official
    ``reve-positions`` bank (T3 = T7 and T5 = P7 share the position)."""
    bank = json.loads(_POS_FILE.read_text())
    names = [REVE_NAME[FM.canonical_channel(c)] for c in channel_names]
    pos = torch.tensor([bank[n] for n in names], dtype=torch.float32)
    assert pos.shape == (len(channel_names), 3), pos.shape
    return pos


def build_reve(cfg, n_channels: int, n_samples: int, n_classes: int, channel_names=None, synthetic: bool = False,
               log=print) -> ReveClassifier:
    from .weights import find_weights, load_into
    if channel_names is None:
        channel_names = FM.CHANNELS[:n_channels]
    assert len(channel_names) == n_channels
    pos = positions_for(channel_names)
    model = ReveClassifier(pos, n_samples, n_classes, dropout=cfg.hp("dropout_lp", 0.0),
                           input_scale=cfg.hp("input_scale", 0.001) / 0.01)   # loader data / 100 -> REVE data / 1000
    if cfg.pretrained:
        wp = find_weights()
        if wp is None:
            if synthetic:
                log("  [synthetic] REVE weights not available: random weights")
            else:
                raise FileNotFoundError("REVE weights not found: run the download cell of the notebook "
                                        "(Hugging Face token, internet on)")
        else:
            model.pretrained_info = load_into(model, wp)
    if cfg.hp("lora_rank", 0):
        apply_reve_lora(model, rank=cfg.hp("lora_rank"), alpha=cfg.hp("lora_alpha", None))
    return model


__all__ = ["REVE_BASE", "REVE_NAME", "ReveClassifier", "apply_reve_lora", "build_reve", "positions_for"]
