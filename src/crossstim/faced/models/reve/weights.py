"""Weights of REVE-Base: downloaded at run time from Hugging Face and loaded with ``strict=True``.

The weights are released under terms of use that forbid redistribution, so they are never stored in the
data package or in the outputs of the notebooks. On Kaggle the Hugging Face token is a notebook secret; the
weights go to a cache outside ``/kaggle/working`` and the resolved revision is recorded with the results.
The safetensors format is read without dependencies (JSON header and buffer) when the ``safetensors``
package is missing.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.error
import urllib.request
from pathlib import Path

import torch

REPO = "brain-bzh/reve-base"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def cache_dir() -> Path:
    from ... import runtime
    d = Path(os.environ.get("FACED_REVE_CACHE", str(runtime.cache_dir() / "reve")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get(url: str, token: str | None, dest: Path | None = None):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(req, timeout=600) as r:
        if dest is None:
            return r.read(), dict(r.headers)
        tmp = Path(str(dest) + ".part")
        with open(tmp, "wb") as fh:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                fh.write(chunk)
        os.replace(tmp, dest)
        return None, dict(r.headers)


def resolve_revision(token: str | None, revision: str = "main") -> str:
    """Commit of the requested revision, recorded with the results."""
    body, _ = _get(f"https://huggingface.co/api/models/{REPO}/revision/{revision}", token)
    return json.loads(body)["sha"]


def download(token: str | None, revision: str | None = None, log=print) -> dict:
    """Download the configuration and the weights to the cache. ``revision`` pins a commit (default:
    ``FACED_REVE_REVISION``, otherwise ``main`` resolved to a commit)."""
    revision = revision or os.environ.get("FACED_REVE_REVISION", "main")
    sha = resolve_revision(token, revision)
    d = cache_dir() / sha
    d.mkdir(parents=True, exist_ok=True)
    cfg_body, _ = _get(f"https://huggingface.co/{REPO}/resolve/{sha}/config.json", token)
    (d / "config.json").write_bytes(cfg_body)
    path = None
    for fname in WEIGHT_FILES:
        dest = d / fname
        if dest.exists():
            path = dest
            break
        try:
            _get(f"https://huggingface.co/{REPO}/resolve/{sha}/{fname}", token, dest)
            path = dest
            break
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    if path is None:
        raise FileNotFoundError(f"no weight file {WEIGHT_FILES} in {REPO}@{sha}")
    info = {"repo": REPO, "revision_requested": revision, "revision": sha, "file": str(path),
            "sha256": sha256(path), "config": json.loads(cfg_body)}
    (d / "download_info.json").write_text(json.dumps(info, indent=1))
    os.environ["FACED_REVE_WEIGHTS"] = str(path)
    log(f"[REVE] weights {REPO}@{sha} -> {path} (sha256 {info['sha256'][:12]}...)")
    return info


def find_weights() -> Path | None:
    p = os.environ.get("FACED_REVE_WEIGHTS")
    if p and Path(p).exists():
        return Path(p)
    for f in WEIGHT_FILES:
        hits = sorted(cache_dir().glob(f"*/{f}"))
        if hits:
            return hits[-1]
    return None


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F64": torch.float64,
       "I64": torch.int64, "I32": torch.int32, "BOOL": torch.bool}


def read_safetensors(path) -> dict[str, torch.Tensor]:
    try:
        from safetensors.torch import load_file
        return load_file(str(path))
    except ImportError:
        pass
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        buf = bytearray(raw[base + s:base + e])
        t = torch.frombuffer(buf, dtype=_DT[meta["dtype"]]) if buf else torch.empty(0, dtype=_DT[meta["dtype"]])
        out[name] = t.reshape(meta["shape"]).clone()
    return out


def load_state(path) -> dict[str, torch.Tensor]:
    path = Path(path)
    if path.suffix == ".safetensors":
        return read_safetensors(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return sd.get("state_dict", sd)


def check_config(cfg: dict, arch: dict) -> None:
    """The configuration of the checkpoint must match the vendored architecture."""
    for k in ("embed_dim", "depth", "heads", "head_dim", "mlp_dim_ratio", "use_geglu", "freqs", "noise_ratio",
              "patch_size", "patch_overlap"):
        if k in cfg:
            assert cfg[k] == arch[k], f"REVE configuration: {k}={cfg[k]} differs from {arch[k]}"


def load_into(model, path) -> dict:
    """Load the encoder (strict) and the ``cls`` query from the Hugging Face checkpoint, as
    ``REVE.from_pretrained`` followed by ``dt.py``. A missing or unexpected tensor is an error (the
    official code only warns)."""
    sd = load_state(path)
    for pref in ("module.", "model.", "reve."):
        if sd and all(k.startswith(pref) for k in sd):
            sd = {k[len(pref):]: v for k, v in sd.items()}
    cls = sd.pop("cls_query_token", None)
    if cls is None:
        raise RuntimeError("cls_query_token is missing from the REVE checkpoint")
    own = model.encoder.state_dict()
    missing, unexpected = sorted(set(own) - set(sd)), sorted(set(sd) - set(own))
    if missing or unexpected:
        raise RuntimeError(f"REVE weights do not match: missing {missing[:8]} ({len(missing)}), "
                           f"unexpected {unexpected[:8]} ({len(unexpected)})")
    model.encoder.load_state_dict(sd, strict=True)
    with torch.no_grad():
        model.cls_query_token.copy_(cls.reshape(model.cls_query_token.shape))
    info = {"path": str(path), "sha256": sha256(path), "n_tensors": len(sd) + 1, "strict": True}
    meta = Path(path).parent / "download_info.json"
    if meta.exists():
        dl = json.loads(meta.read_text())
        info["revision"] = dl.get("revision")
        check_config(dl.get("config", {}), model_arch(model))
    return info


def model_arch(model) -> dict:
    from .model import REVE_BASE
    enc = model.encoder
    return {**REVE_BASE, "embed_dim": enc.embed_dim, "freqs": enc.freqs, "patch_size": enc.patch_size,
            "patch_overlap": enc.overlap_size, "noise_ratio": enc.noise_ratio,
            "depth": len(enc.transformer.layers)}
