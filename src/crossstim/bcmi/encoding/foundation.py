"""Frozen LaBraM-Base and CBraMod: verified loading, tokens per layer and statistics of the layer outputs.

- LaBraM: the ``Labram`` class of braindecode 1.8.1 with the weights released by the authors (``labram-base.pth`` of
  the repository ``935963004/LaBraM`` at commit ``c431221e``, SHA-256 checked). The file is the checkpoint of the
  pretraining: the ``student`` is taken and its keys are renamed (``pos_embed`` -> ``position_embedding``,
  ``time_embed`` -> ``temporal_embedding``, ``patch_embed.convX`` -> ``patch_embed.temporal_conv.convX``,
  ``mlp.fc1/fc2`` -> ``mlp.0/2``); the mask token, the head of the tokenizer and the projection heads are left out.
  After loading only the classification head, never used, is missing.
- CBraMod: the ``CBraMod`` class of braindecode 1.8.1 with ``pretrained_weights.pth`` of ``weighting666/CBraMod`` at
  ``500543c7``: same keys, except the classification head.
- Random versions: same architecture, initialization of braindecode after ``torch.manual_seed(1)``.
- Tokens: output of blocks 6 and 12, without the CLS token of LaBraM, shape ``(B, C, P, 200)``.

Both models expect 200 Hz in units of 0.1 mV and take windows of 5 s.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

LAYERS = (6, 12)
PATCH = 200
RANDOM_SEED = 1
KINDS = ("labram", "labram_random", "cbramod", "cbramod_random")
SHA256 = {"labram": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
          "cbramod": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"}


def model_name(kind: str) -> tuple[str, str]:
    """(model, init) of a kind, as used in the folders of the tokens."""
    model = "labram-base" if kind.startswith("labram") else "cbramod"
    return model, "random" if kind.endswith("_random") else "pretrained"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _checked(path: Path, kind: str) -> Path:
    if sha256(path) != SHA256[kind]:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return path


def labram_state(ckpt: Path) -> dict:
    """Encoder weights of the student of the LaBraM checkpoint, with the key names of braindecode."""
    sd = torch.load(_checked(ckpt, "labram"), map_location="cpu", weights_only=False)["model"]
    out = {}
    for k, v in sd.items():
        if not k.startswith("student.") or k == "student.mask_token" or k.startswith("student.lm_head"):
            continue
        k = k[len("student."):]
        k = {"pos_embed": "position_embedding", "time_embed": "temporal_embedding"}.get(k, k)
        if k.startswith("patch_embed."):
            k = "patch_embed.temporal_conv." + k[len("patch_embed."):]
        k = k.replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.2.")
        out[k] = v
    return out


def build(kind: str, n_chans: int, weights: Path | None = None, n_times: int = 1000) -> torch.nn.Module:
    """Frozen model in evaluation mode; ``weights`` is the checkpoint of the pretrained kinds."""
    from braindecode.models import CBraMod, Labram

    if kind not in KINDS:
        raise ValueError(kind)
    torch.manual_seed(RANDOM_SEED)
    if kind.startswith("labram"):
        m = Labram(n_times=n_times, n_chans=n_chans, n_outputs=1, sfreq=200)
        if kind == "labram":
            st = labram_state(Path(weights))
            # both implementations add rows 0..P-1 of the 16 temporal embeddings: keep the rows this window needs
            st["temporal_embedding"] = st["temporal_embedding"][:, : m.temporal_embedding.shape[1]]
            res = m.load_state_dict(st, strict=False)
    else:
        m = CBraMod(n_chans=n_chans, n_times=n_times, n_outputs=1, sfreq=200)
        if kind == "cbramod":
            sd = torch.load(_checked(Path(weights), "cbramod"), map_location="cpu", weights_only=False)
            res = m.load_state_dict(sd, strict=False)
    if not kind.endswith("_random"):
        if res.unexpected_keys or any(not k.startswith("final_layer") for k in res.missing_keys):
            raise ValueError(f"{kind} keys: missing {res.missing_keys}, unexpected {res.unexpected_keys}")
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def blocks(m: torch.nn.Module, kind: str):
    if kind.startswith("labram"):
        return m.blocks
    return m.backbone.encoder.layers if hasattr(m, "backbone") else m.encoder.layers


def _forward(m: torch.nn.Module, kind: str, x: torch.Tensor, ch_names: list[str]) -> None:
    if kind.startswith("labram"):
        m(x, ch_names=ch_names)
    else:
        m(x)  # braindecode CBraMod rearranges (B, C, T) into 1-s patches itself


@torch.no_grad()
def tokens(m: torch.nn.Module, kind: str, x: torch.Tensor, ch_names: list[str]) -> dict[int, torch.Tensor]:
    """``x (B, C, T)`` in 0.1 mV, T a multiple of 200 -> {layer: ``(B, C, P, 200)``} for the layers 6 and 12."""
    B, C, T = x.shape
    P = T // PATCH
    store: dict[int, torch.Tensor] = {}
    hooks = [blocks(m, kind)[layer - 1].register_forward_hook(lambda _m, _i, o, layer=layer: store.__setitem__(layer, o))
             for layer in LAYERS]
    try:
        _forward(m, kind, x, ch_names)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for layer, o in store.items():
        o = o[0] if isinstance(o, tuple) else o
        if kind.startswith("labram"):
            o = o[:, 1:, :]  # drop CLS; patches are channel-major (C, P)
        out[layer] = o.reshape(B, C, P, -1)
    return out


# ------------------------------------------------------------------------------------------------ layer statistics
@torch.no_grad()
def layer_outputs(m: torch.nn.Module, kind: str, x: torch.Tensor, ch_names: list[str]) -> dict[str, torch.Tensor]:
    """Output of the patch embedding and of every block, one row per window: ``{layer: (B, features)}``."""
    store: dict[str, torch.Tensor] = {}
    bl = blocks(m, kind)
    hooks = [bl[i].register_forward_hook(lambda _m, _i, o, i=i: store.__setitem__(f"block{i + 1}", o)) for i in range(len(bl))]
    emb = m.patch_embed if hasattr(m, "patch_embed") else getattr(getattr(m, "backbone", m), "patch_embedding", None)
    if emb is not None:
        hooks.append(emb.register_forward_hook(lambda _m, _i, o: store.__setitem__("embedding", o)))
    try:
        _forward(m, kind, x, ch_names)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for k, o in store.items():
        o = o[0] if isinstance(o, tuple) else o
        if kind.startswith("labram") and k != "embedding" and o.shape[1] == x.shape[1] * (x.shape[2] // PATCH) + 1:
            o = o[:, 1:, :]
        out[k] = o.reshape(x.shape[0], -1).double().cpu()
    return out


def output_statistics(A: torch.Tensor) -> dict:
    """Statistics of a ``(windows, features)`` output.

    - ``between_window_share``: variance over the windows of every feature, averaged, over the total variance;
    - ``mean_abs_cos_between_windows``: mean absolute cosine between the outputs of different windows (close to 1
      when the output is almost the same for every window);
    - ``participation_ratio``: effective rank of the centred matrix.
    """
    finite = torch.isfinite(A)
    a = torch.where(finite, A, torch.zeros_like(A))
    tot = a.var().item()
    between = a.var(dim=0).mean().item()
    an = a / a.norm(dim=1, keepdim=True).clamp_min(1e-30)
    C = an @ an.T
    n = C.shape[0]
    off = (C.abs().sum() - C.diagonal().abs().sum()) / (n * (n - 1))
    s = torch.linalg.svdvals(a - a.mean(dim=0)) ** 2
    pr = float(s.sum() ** 2 / (s**2).sum()) if s.sum() > 0 else 0.0
    return {"nonfinite_share": float(1 - finite.double().mean()), "sd": float(np.sqrt(tot)),
            "between_window_share": between / tot if tot > 0 else 0.0, "mean_abs_cos_between_windows": float(off),
            "participation_ratio": pr}
