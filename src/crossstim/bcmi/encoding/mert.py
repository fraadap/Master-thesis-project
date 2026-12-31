"""MERT representations of the music on the token grid.

MERT-v1-95M (Li et al. 2023), revision ``MERT_REVISION`` of ``m-a-p/MERT-v1-95M``: the code of the model is read and
imported from file as a local package, without ``trust_remote_code``, and the weights are loaded with
``torch.load(weights_only=True)``; SHA-256 checksums are verified. Licensed CC BY-NC 4.0. The hidden states of the 13
layers at 75 Hz are averaged over every patch of 1 s.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

MERT_REPO = "m-a-p/MERT-v1-95M"
MERT_REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
SHA256 = {
    "pytorch_model.bin": "a2b8b747f72c06e0595aeae41ae5473f4364938c6b39b2c58be38c48e6bd3fcd",
    "modeling_MERT.py": "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c",
    "configuration_MERT.py": "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03",
    "config.json": "ea2627c4c7825cd66f3c944b6b966331604c35928174e0100cd4a82829424e32",
}
SR, FRAME_HZ, N_LAYERS, DIM = 24000, 75, 13, 768


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_mert(weights_dir: Path, device: str = "cuda") -> tuple[torch.nn.Module, dict]:
    """Frozen model in evaluation mode and its metadata (hashes, keys)."""
    weights_dir = Path(weights_dir)
    for f, h in SHA256.items():
        got = _sha(weights_dir / f)
        if got != h:
            raise RuntimeError(f"SHA-256 mismatch for {f}: {got}")
    pkg = types.ModuleType("mert_code")
    pkg.__path__ = [str(weights_dir)]
    sys.modules["mert_code"] = pkg
    conf_mod = importlib.import_module("mert_code.configuration_MERT")
    model_mod = importlib.import_module("mert_code.modeling_MERT")
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    config = conf_mod.MERTConfig(**{k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("architectures", "auto_map")})
    model = model_mod.MERTModel(config)
    sd = torch.load(
        weights_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    res = model.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if k != "masked_spec_embed"]
    if missing:
        raise RuntimeError(f"missing keys in the MERT state_dict: {missing[:10]}")
    model.eval().requires_grad_(False).to(device)
    meta = {"repo": MERT_REPO, "revision": MERT_REVISION, "sha256": SHA256, "unexpected_keys": list(res.unexpected_keys),
            "missing_keys": list(res.missing_keys), "n_params": int(sum(p.numel() for p in model.parameters()))}
    return model, meta


def wav_hidden_states(
    model: torch.nn.Module, wav: Path, device: str = "cuda"
) -> np.ndarray:
    """``(13, T, 768)`` float32 for the whole WAV (24 kHz, mono, normalized)."""
    import librosa

    y, _ = librosa.load(wav, sr=SR, mono=True)
    y = (y - y.mean()) / np.sqrt(y.var() + 1e-7)
    # transformers 5 no longer fills ``hidden_states`` for MERT's custom forward: the 13 states are
    # captured with hooks, as transformers 4 returned them for HubertEncoder (input of the first
    # block after the positional convolution and the layer norm, then the output of every block)
    states: list[torch.Tensor] = []
    hooks = [
        model.encoder.layer_norm.register_forward_hook(lambda m, i, o: states.append(o))
    ]
    hooks += [lay.register_forward_hook(lambda m, i, o: states.append(o[0] if isinstance(o, tuple) else o)) for lay in model.encoder.layers]
    try:
        with torch.inference_mode():
            model(torch.as_tensor(y[None], dtype=torch.float32, device=device))
    finally:
        for h in hooks:
            h.remove()
    if len(states) != N_LAYERS:
        raise RuntimeError(f"captured {len(states)} hidden states, expected {N_LAYERS}")
    return torch.stack(states)[:, 0].float().cpu().numpy()


def window_means(hidden: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Mean of the frames (at 75 Hz) in the window ``[t, t + 1]`` for every ``t``; 0 outside the WAV.

    ``(13, T, D)`` -> ``(n, 13, D)``.
    """
    T = hidden.shape[1]
    t_frame = np.arange(T) / FRAME_HZ
    cs = np.concatenate([np.zeros((hidden.shape[0], 1, hidden.shape[2]), np.float64), np.cumsum(hidden, axis=1, dtype=np.float64)], axis=1)
    out = np.zeros((len(starts), hidden.shape[0], hidden.shape[2]), np.float32)
    for i, t in enumerate(starts):
        a, b = np.searchsorted(t_frame, t), np.searchsorted(t_frame, t + 1.0)
        if b > a:
            out[i] = ((cs[:, b] - cs[:, a]) / (b - a)).astype(np.float32)
    return out
