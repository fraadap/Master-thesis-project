"""Frozen REVE encoder for the tokens of the affective BCMI recordings, through braindecode.

- Architecture: ``braindecode.models.REVE`` (version 1.8.1), built without network access: the position-bank loader of
  braindecode (which downloads ``positions.json``) is replaced during construction; the positions come from the bank
  of the authors read from verified local files.
- Weights: ``init="pretrained"`` checks the SHA-256 of the safetensors file before reading it, then compares keys and
  shapes strictly with the ``state_dict`` (the head ``final_layer`` excluded); ``init="random"`` sets the seed and
  builds the model with random weights.
- Precision: TF32 off, float32 matmul "highest", deterministic algorithms (``CUBLAS_WORKSPACE_CONFIG`` required on
  CUDA). Attention ``naive`` (matmul + softmax) by default.
- Tokens: channel x patch outputs of the requested layers (0 = input embedding, ``depth`` = last layer).

The weights are distributed by their authors under the REVE Responsible Use License and are not part of this
repository.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ARCH = {
    "base": dict(embed_dim=512, depth=22, heads=8, head_dim=64, mlp_dim_ratio=2.66, use_geglu=True, freqs=4,
                 patch_size=200, patch_overlap=20),
}
WEIGHTS = {"base": {"repo": "brain-bzh/reve-base", "revision": "dc2a075c287bb2f6c04ee5875bd79535a0f7dba6",
                    "sha256": "8ecc650619598748286c2457f81f5c6bd12e8bb59db44f7b02af1955c44de8fe", "size": 276773456}}
BRAINDECODE_VERSION = "1.8.1"
BRAINDECODE_REVE_SHA256 = "30cb97e2412dfa8badf7438df03911ea747ed215a40b42e3e91534049fa94c75"
REPRESENTATIONS = ("R1", "R1_last", "R2", "R3", "R4")
CUBLAS_WORKSPACE = ":4096:8"
BANK_REPO = "brain-bzh/reve-positions"
BANK_REVISION = "befa5b57a455b77cf302daf610c2e9ed8140bace"
BANK_SHA256 = {"model.safetensors": "4b793820b9df0998667deb6c8ce2dbb86b38221d5165c1844bc4971941b13f13",
               "config.json": "8e89acf4d27cf1d24815add8df771e6cf138b68846e60796db57e36f1ec8d6f8"}
NON_EEG = frozenset({"GSR", "ECG", "VA1", "VA2", "VAtarg"})
BANK_RENAMES = {"FPz": "Fpz"}  # spelling of the EDF -> spelling of the bank


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bank_names(ch_names: list[str]) -> list[str]:
    """Channel names of the EDF in the spelling of the bank (``FPz -> Fpz``, otherwise identity)."""
    return [BANK_RENAMES.get(c, c) for c in ch_names]


@dataclass(frozen=True)
class PositionBank:
    """Position bank: names (order of the file) and coordinates ``(N, 3)`` float32."""

    names: tuple[str, ...]
    xyz: np.ndarray
    revision: str = BANK_REVISION

    def __post_init__(self) -> None:
        if self.xyz.shape != (len(self.names), 3):
            raise ValueError(f"bank shape {self.xyz.shape} != ({len(self.names)}, 3)")

    @property
    def mapping(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.names)}

    def lookup(self, channel_names: list[str], strict: bool = True) -> np.ndarray:
        """Coordinates ``(C, 3)`` in the order of ``channel_names``.

        ``strict=True``: error if a name is not in the bank (exact match). ``strict=False``: as the authors, unknown names
        are dropped (misaligned rows).
        """
        mp = self.mapping
        missing = [c for c in channel_names if c not in mp]
        if missing and strict:
            raise KeyError(
                f"channels not in the position bank (exact match): {missing}"
            )
        idx = [mp[c] for c in channel_names if c in mp]
        return self.xyz[idx]


def load_bank(bank_dir: Path | str, verify: bool = True) -> PositionBank:
    """Read the bank from ``bank_dir`` (``model.safetensors`` + ``config.json``), verifying the SHA-256 of both files first."""
    from safetensors.numpy import load_file

    bank_dir = Path(bank_dir)
    if verify:
        for fname, expected in BANK_SHA256.items():
            got = sha256_file(bank_dir / fname)
            if got != expected:
                raise ValueError(f"SHA-256 mismatch for {fname}: {got} != {expected}")
    names = json.loads((bank_dir / "config.json").read_text(encoding="utf-8"))[
        "position_names"
    ]
    xyz = load_file(str(bank_dir / "model.safetensors"))["embedding"].astype(np.float32)
    return PositionBank(names=tuple(names), xyz=xyz)


def assert_aligned(ch_names: list[str], positions: np.ndarray) -> None:
    """Error if the positions are not one per channel or if a channel is not EEG."""
    bad = [c for c in ch_names if c in NON_EEG]
    if bad:
        raise ValueError(f"non-EEG channels in the REVE input: {bad}")
    if np.asarray(positions).shape != (len(ch_names), 3):
        raise ValueError(f"positions {np.asarray(positions).shape} do not match {len(ch_names)} channels")


def configure_precision(device: str) -> dict:
    """TF32 off (new API of torch >= 2.9), float32 matmul "highest", deterministic algorithms.

    On CUDA it requires ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` in the environment before CUDA starts. Returns the actual
    values, to be recorded.
    """
    if (
        str(device).startswith("cuda")
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE
    ):
        raise RuntimeError(f"set CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE} in the environment before starting Python")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "ieee"
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
        "cudnn_fp32_precision": torch.backends.cudnn.fp32_precision,
        "cudnn_conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
        "cudnn_rnn_fp32_precision": torch.backends.cudnn.rnn.fp32_precision,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "num_threads": torch.get_num_threads(),
    }


class _NoNetworkBank(torch.nn.Module):
    """Replacement of the ``RevePositionBank`` of braindecode during construction: no download.

    The positions are always passed explicitly to ``encode``.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def forward(self, channel_names: list[str]) -> torch.Tensor:  # pragma: no cover
        raise RuntimeError(
            "positions must come from the position bank of the authors"
        )


@contextlib.contextmanager
def _offline_braindecode() -> Iterator[None]:
    import braindecode.models.reve as bd_reve

    original = bd_reve.RevePositionBank
    bd_reve.RevePositionBank = _NoNetworkBank
    try:
        yield
    finally:
        bd_reve.RevePositionBank = original


def braindecode_reve_file() -> Path:
    import braindecode.models.reve as bd_reve

    return Path(bd_reve.__file__)


def build_model(arch: dict, attention_impl: str = "naive") -> torch.nn.Module:
    """``braindecode.models.REVE`` with the architecture ``arch``, pooling query, minimal (unused) head and attention
    ``naive`` (matmul + softmax) or ``sdpa``.
    """
    from braindecode.models import REVE

    if attention_impl not in ("naive", "sdpa"):
        raise ValueError(f"unknown attention_impl {attention_impl!r}")
    with _offline_braindecode():
        model = REVE(n_outputs=1, attention_pooling=True, **arch)
    for layer_attn, _ff in model.transformer.layers:
        layer_attn.attend.use_sdpa = attention_impl == "sdpa"
    return model


def encoder_state_keys(model: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    """Keys and shapes of the ``state_dict`` comparable with the safetensors file (without ``final_layer``)."""
    return {k: tuple(v.shape) for k, v in model.state_dict().items() if not k.startswith("final_layer.")}


def key_mismatches(model_keys: dict[str, tuple[int, ...]], file_keys: dict[str, tuple[int, ...]]) -> dict:
    """Differences between the keys of the model and of the file: missing, unexpected, different shapes."""
    return {
        "missing_in_file": sorted(set(model_keys) - set(file_keys)),
        "unexpected_in_file": sorted(set(file_keys) - set(model_keys)),
        "shape_mismatch": sorted(k for k in set(model_keys) & set(file_keys) if model_keys[k] != file_keys[k]),
    }


@dataclass
class ReveEncoder:
    """Frozen encoder with its representations."""

    model: torch.nn.Module
    meta: dict = field(default_factory=dict)
    device: str = "cpu"

    @property
    def embed_dim(self) -> int:
        return int(self.model.embed_dim)

    def encode(self, eeg: torch.Tensor, pos: torch.Tensor, reps: tuple[str, ...] = REPRESENTATIONS) -> dict[str, torch.Tensor]:
        """``eeg (B, C, T)``, ``pos (B, C, 3)`` -> requested representations (tensors on the CPU)."""
        unknown = set(reps) - set(REPRESENTATIONS)
        if unknown:
            raise ValueError(f"unknown representations {sorted(unknown)}")
        b, c, _ = eeg.shape
        with torch.inference_mode():
            outs = self.model(eeg.to(self.device, torch.float32), pos.to(self.device, torch.float32), return_output=True)
            last = outs[-1]
            n_tok = last.shape[1]
            h = n_tok // c
            res: dict[str, torch.Tensor] = {}
            if "R1" in reps:
                res["R1"] = attention_pool(
                    torch.cat(outs, dim=1), self.model.cls_query_token
                )
            if "R1_last" in reps:
                res["R1_last"] = attention_pool(last, self.model.cls_query_token)
            if "R2" in reps:
                res["R2"] = last.mean(dim=1)
            if "R3" in reps:
                res["R3"] = last.reshape(b, c, h, -1).mean(dim=2)
            if "R4" in reps:
                res["R4"] = torch.stack([o.mean(dim=1) for o in outs], dim=1)
        return {k: v.detach().cpu() for k, v in res.items()}

    def encode_windows(self, windows: np.ndarray, pos: np.ndarray, batch_size: int, reps: tuple[str, ...] = REPRESENTATIONS) -> dict[str, np.ndarray]:
        """Windows ``(N, C, T)`` of a run in batches of fixed size: the last batch is padded with zeros up to
        ``batch_size`` and the padding outputs are discarded.
        """
        n = len(windows)
        out: dict[str, list[np.ndarray]] = {r: [] for r in reps}
        pos_t = torch.as_tensor(pos, dtype=torch.float32)
        for start in range(0, n, batch_size):
            chunk = np.asarray(windows[start : start + batch_size], dtype=np.float32)
            k = len(chunk)
            if k < batch_size:
                chunk = np.concatenate([chunk, np.zeros((batch_size - k, *chunk.shape[1:]), np.float32)])
            x = torch.from_numpy(chunk)
            res = self.encode(x, pos_t.expand(batch_size, -1, -1), reps)
            for r in reps:
                out[r].append(res[r][:k].numpy())
        return {r: np.concatenate(v) for r, v in out.items()}

    def encode_tokens(self, eeg: torch.Tensor, pos: torch.Tensor, layers: tuple[int, ...]) -> dict[int, torch.Tensor]:
        """Channel x patch tokens of the outputs ``layers`` of ``return_output`` (0 = input embedding, ``depth`` = last
        layer): ``{layer: (B, C, P, E)}`` on the CPU, in channel-then-patch order.
        """
        b, c, _ = eeg.shape
        with torch.inference_mode():
            outs = self.model(eeg.to(self.device, torch.float32), pos.to(self.device, torch.float32), return_output=True)
            if len(outs) != int(self.model.depth) + 1:
                raise RuntimeError(f"expected {int(self.model.depth) + 1} outputs, got {len(outs)}")
            h = outs[-1].shape[1] // c
            return {
                lay: outs[lay].reshape(b, c, h, -1).detach().cpu() for lay in layers
            }

    def encode_windows_tokens(self, windows: np.ndarray, pos: np.ndarray, batch_size: int, layers: tuple[int, ...]) -> dict[int, np.ndarray]:
        """As :meth:`encode_windows` (fixed batch with padding) but with the tokens of the layers ``layers``: ``{layer: (N, C, P, E)}`` float32."""
        n = len(windows)
        out: dict[int, list[np.ndarray]] = {lay: [] for lay in layers}
        pos_t = torch.as_tensor(pos, dtype=torch.float32)
        for start in range(0, n, batch_size):
            chunk = np.asarray(windows[start : start + batch_size], dtype=np.float32)
            k = len(chunk)
            if k < batch_size:
                chunk = np.concatenate([chunk, np.zeros((batch_size - k, *chunk.shape[1:]), np.float32)])
            res = self.encode_tokens(torch.from_numpy(chunk), pos_t.expand(batch_size, -1, -1), layers)
            for lay in layers:
                out[lay].append(res[lay][:k].numpy())
        return {lay: np.concatenate(v) for lay, v in out.items()}


def attention_pool(tokens: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Pooling of the authors: ``softmax(q x^T / sqrt(E)) x`` over the tokens, without projections.

    ``tokens (B, N, E)``, ``query (1, 1, E)`` -> ``(B, E)``.
    """
    e = tokens.shape[-1]
    q = query.expand(tokens.shape[0], -1, -1)
    w = torch.softmax(torch.matmul(q, tokens.transpose(-1, -2)) / (e**0.5), dim=-1)
    return torch.matmul(w, tokens).squeeze(1)


def load_reve(size: str = "base", init: str = "random", seed: int | None = None, weights_path: Path | str | None = None,
              attention_impl: str = "naive", device: str = "cpu") -> ReveEncoder:
    """Frozen encoder.

    - ``init="random"``: ``torch.manual_seed(seed)`` then construction (random weights and query).
    - ``init="pretrained"``: SHA-256 of ``weights_path`` verified before reading, strict comparison of the keys
      (``final_layer`` excluded) and loading. ``query_present`` in the metadata says whether ``cls_query_token`` comes
      from the file.
    """
    if size not in ARCH:
        raise ValueError(f"unknown size {size!r}")
    meta = {"size": size, "init": init, "seed": seed, "attention_impl": attention_impl, "arch": ARCH[size],
            "braindecode_version": None, "braindecode_reve_sha256": None}
    import braindecode

    meta["braindecode_version"] = braindecode.__version__
    meta["braindecode_reve_sha256"] = sha256_file(braindecode_reve_file())
    if init == "random":
        if seed is None:
            raise ValueError("init='random' needs a seed")
        torch.manual_seed(int(seed))
        model = build_model(ARCH[size], attention_impl)
        meta["query_present"] = "random"
    elif init == "pretrained":
        if weights_path is None:
            raise ValueError("init='pretrained' needs weights_path")
        from safetensors.torch import load_file

        spec = WEIGHTS[size]
        got = sha256_file(weights_path)
        if got != spec["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {weights_path}: {got} != {spec['sha256']}"
            )
        torch.manual_seed(0)  # only the unused head is left at its initialisation
        model = build_model(ARCH[size], attention_impl)
        state = load_file(str(weights_path))
        mm = key_mismatches(
            encoder_state_keys(model), {k: tuple(v.shape) for k, v in state.items()}
        )
        meta["query_present"] = "cls_query_token" in state
        if not meta["query_present"]:
            mm["missing_in_file"] = [
                k for k in mm["missing_in_file"] if k != "cls_query_token"
            ]
        if any(mm.values()):
            raise ValueError(f"strict key check failed: {mm}")
        model.load_state_dict(state, strict=False)
        meta.update(
            {"weights_sha256": got, "revision": spec["revision"], "repo": spec["repo"]}
        )
    else:
        raise ValueError(f"unknown init {init!r}")
    model.eval().requires_grad_(False).to(device)
    meta["n_params_encoder"] = int(sum(v.numel() for k, v in model.state_dict().items() if not k.startswith("final_layer.")))
    return ReveEncoder(model=model, meta=meta, device=device)
