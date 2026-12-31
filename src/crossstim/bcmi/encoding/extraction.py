"""Representations of the EEG on the token grid: REVE, LaBraM and CBraMod tokens and the slow EEG.

Every representation is stored with one file per run, ``<folder>/<phase>/<run>.npz``, holding ``tokens``
``(N, C, 11, E)``, the window table of the input cache and ``patch_t0_seg`` ``(N, 11)``, the start of every patch
from the start of its segment. The tokens of the models are saved in float16 after checking that the relative error
against float32 stays below ``1e-3``; the slow EEG is kept in float32.

- REVE-Base: tokens of the requested layers (0 = input embedding, 22 = last), pretrained or with random weights
  (seed 1), from the input windows of 10 s;
- LaBraM-Base and CBraMod: every window of 10 s is split into two halves of 5 s, giving 10 patches of 1 s at
  ``[j, j + 1)`` s. REVE position ``k`` (start ``0.9 k`` s, 11 per window) takes the patch that contains its centre
  ``0.9 k + 0.5``, i.e. patch ``floor(0.9 k + 0.5)`` (patch 5 serves positions 5 and 6). The window table and the
  patch starts are copied from the REVE tokens of the same run, after checking that the windows are the same;
- slow EEG: the REVE input band-passed between 1 and 4 Hz on the patch grid (:func:`grid.band_wave_patches`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.encoding import foundation as fm
from crossstim.bcmi.encoding.data import token_dir
from crossstim.bcmi.encoding.grid import SLOW_BAND_HZ, band_wave_patches, patch_starts

MAX_REL_FP16 = 1e-3
POS = np.floor(0.9 * np.arange(11) + 0.5).astype(int)  # REVE position k -> 1-s patch index within the 10-s window
REVE_RANDOM_SEED = 1


def slow_dir() -> Path:
    return paths.work_root() / "derived" / "tokens" / "slow-eeg_1-4hz"


def input_file(model: str, run: str) -> Path:
    return paths.work_root() / "derived" / "fm_input" / model / run.split("_", 1)[0] / f"{run}.npz"


def stimulus_runs(presentations: pd.DataFrame) -> list[str]:
    """Runs that contain at least one presentation of the encoding analyses."""
    return sorted(presentations.run_id.unique())


def _save(target: Path, tokens: np.ndarray, win_table, patch_t0: np.ndarray, meta: dict, fp16: bool = True) -> float:
    """Write a token file atomically; returns the float16 relative error (0 when stored in float32)."""
    if not np.isfinite(tokens).all():
        raise FloatingPointError(f"non-finite tokens for {target}")
    rel = 0.0
    if fp16:
        t16 = tokens.astype(np.float16)
        rel = float(np.linalg.norm(t16.astype(np.float32) - tokens) / max(np.linalg.norm(tokens), 1e-12))
        if rel >= MAX_REL_FP16:
            raise ValueError(f"{target}: float16 relative error {rel:.2e} >= {MAX_REL_FP16}")
        tokens = t16
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp.npz")
    np.savez(tmp, tokens=tokens, patch_t0_seg=patch_t0, win_table=np.asarray(win_table),
             meta=np.array(json.dumps({**meta, "fp16_rel_err": rel}, default=str)))
    os.replace(tmp, target)
    return rel


def reve_tokens(runs: list[str], init: str, layers: tuple[int, ...], bank_dir: Path, weights: Path | None = None,
                device: str = "cuda", batch_size: int = 64) -> dict:
    """REVE-Base tokens of ``runs`` (pretrained from ``weights`` or random with seed 1)."""
    from crossstim.bcmi.encoding.reve import assert_aligned, configure_precision, load_bank, load_reve

    precision = configure_precision(device)
    bank = load_bank(bank_dir)
    names0 = json.loads(str(np.load(input_file("reve", runs[0]), allow_pickle=False)["ch_names"]))
    positions = bank.lookup(names0)
    enc = load_reve("base", init=init, seed=REVE_RANDOM_SEED if init == "random" else None, weights_path=weights,
                    device=device)
    meta = {**enc.meta, "precision": precision, "bank_revision": bank.revision, "batch": batch_size}
    worst = 0.0
    for run in runs:
        targets = {lay: token_dir("reve-base", lay, init) / run.split("_", 1)[0] / f"{run}.npz" for lay in layers}
        if all(t.exists() for t in targets.values()):
            continue
        z = np.load(input_file("reve", run), allow_pickle=False)
        assert_aligned(json.loads(str(z["ch_names"])), positions)
        wt = json.loads(str(z["win_table"]))
        res = enc.encode_windows_tokens(z["windows"], positions, batch_size, layers)
        starts = patch_starts(np.array([w["t0_seg_s"] for w in wt]), res[layers[0]].shape[2])
        for lay, tok in res.items():
            worst = max(worst, _save(targets[lay], tok, json.dumps(wt), starts, {**meta, "layer": lay}))
    return {"runs": len(runs), "worst_fp16_rel": worst}


def fm_tokens(runs: list[str], kind: str, weights: Path | None = None, device: str = "cuda", batch: int = 128) -> dict:
    """LaBraM or CBraMod tokens of the layers 6 and 12 of ``runs`` on the grid of the REVE tokens."""
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, init = fm.model_name(kind)
    src = "labram" if kind.startswith("labram") else "cbramod"
    C = int(np.load(input_file(src, runs[0]), allow_pickle=False)["windows"].shape[1])
    net = fm.build(kind, C, weights).to(device)
    reve = token_dir("reve-base", 22)
    worst = 0.0
    for run in runs:
        phase = run.split("_", 1)[0]
        outs = {lay: token_dir(model, lay, init) / phase / f"{run}.npz" for lay in fm.LAYERS}
        if all(p.exists() for p in outs.values()):
            continue
        z = np.load(input_file(src, run), allow_pickle=False)
        names = json.loads(str(z["ch_names"]))
        wt = json.loads(str(z["win_table"]))
        rz = np.load(reve / phase / f"{run}.npz", allow_pickle=False)
        if [w["window_id"] for w in json.loads(str(rz["win_table"]))] != [w["window_id"] for w in wt]:
            raise ValueError(f"{run}: windows differ from the REVE tokens")
        w = torch.as_tensor(z["windows"])
        N = w.shape[0]
        halves = torch.cat([w[..., :1000], w[..., 1000:]])  # (2N, C, 1000): first halves, then second halves
        acc: dict[int, list] = {lay: [] for lay in fm.LAYERS}
        for i in range(0, 2 * N, batch):
            tk = fm.tokens(net, kind, halves[i : i + batch].to(device), names)
            for lay in fm.LAYERS:
                acc[lay].append(tk[lay].float().cpu())
        for lay in fm.LAYERS:
            t = torch.cat(acc[lay])  # (2N, C, 5, E)
            full = torch.cat([t[:N], t[N:]], dim=2)  # (N, C, 10, E): patches 0-4 then 5-9
            meta = {"kind": kind, "layer": lay, "grid": "REVE positions, patch floor(0.9k + 0.5)", "window_s": 5,
                    "channels": names}
            worst = max(worst, _save(outs[lay], full[:, :, POS, :].numpy(), rz["win_table"], rz["patch_t0_seg"], meta))
    return {"kind": kind, "runs": len(runs), "worst_fp16_rel": worst}


def slow_eeg(runs: list[str]) -> int:
    """Slow EEG of ``runs`` from the REVE input windows; returns the number of windows written."""
    n = 0
    for run in runs:
        target = slow_dir() / run.split("_", 1)[0] / f"{run}.npz"
        if target.exists():
            continue
        z = np.load(input_file("reve", run), allow_pickle=False)
        w, wt = z["windows"], json.loads(str(z["win_table"]))
        x = band_wave_patches(w).astype(np.float32)
        meta = {"kind": "slow EEG", "band_hz": list(SLOW_BAND_HZ), "form": "waveform, 10 bins of 100 ms per patch",
                "filter": "Butterworth 4, sosfiltfilt per window"}
        _save(target, x, json.dumps(wt), patch_starts(np.array([v["t0_seg_s"] for v in wt]), x.shape[2]), meta, fp16=False)
        n += len(w)
    return n
