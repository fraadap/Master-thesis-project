"""Access to the packed FACED data (see ``scripts/faced/pack_faced.py``).

The package holds one float16 array of shape (subjects, 28 clips, 32 channels, 6000 samples): the last
30 s of every clip of the preprocessed release, resampled to 200 Hz. Trials are returned in microvolts
multiplied by ``scale`` (0.01 by default, the ``data / 100`` convention of CBraMod; the spectral
features use ``scale=1``). A synthetic version with the same layout is available for tests and dry runs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import meta as FM
from . import runtime

F16_SAT = 65000.0   # float16 saturates at +-65504; values are clipped here before the cast


def task_labels(task: str, clip_labels=FM.CLIP_LABELS, clip_valence=FM.CLIP_VALENCE) -> np.ndarray:
    """Label of every clip for a task; -1 marks a clip excluded from the task.

    ``emo9``: the nine categories; ``val2``: positive (1) against negative (0) categories, neutral clips
    excluded; ``clip28``: the identity of the clip. The self-report tasks (``sr_*``) have one label per
    subject and clip, built in :mod:`crossstim.faced.selfreport.targets`; here every clip is kept.
    """
    clip_labels = np.asarray(clip_labels)
    if task == "emo9":
        return clip_labels.copy()
    if task == "val2":
        v = np.asarray(clip_valence)
        return np.where(v > 0, 1, np.where(v < 0, 0, -1))
    if task == "clip28":
        return np.arange(len(clip_labels))
    if task.startswith("sr_"):
        return np.zeros(len(clip_labels), dtype=int)
    raise ValueError(f"unknown task: {task}")


class FacedAdapter:
    name = "faced"
    fs = FM.FS_TARGET
    DATA_FILE = "faced_200hz_f16.npy"

    def __init__(self, root: str | Path | None = None, synthetic: bool = False, scale: float = 0.01,
                 synth_subjects: int = FM.N_SUBJECTS, cache_dir: Path | None = None):
        self.root = Path(root) if root else None
        self.synthetic = synthetic
        self.default_scale = scale
        self.synth_subjects = synth_subjects
        self.meta: dict = {}
        self._data = None
        self._band_cache: dict = {}
        self.cache_dir = cache_dir

    # ------------------------------------------------------------------ loading
    def load(self) -> "FacedAdapter":
        if self.synthetic:
            self.meta = synthetic_meta(self.synth_subjects)
            return self
        meta_path = self._locate_meta()
        self.meta = json.loads(meta_path.read_text())
        data_path = meta_path.parent / self.DATA_FILE
        assert data_path.exists(), f"{data_path} is missing: the data package is incomplete."
        self._data = np.load(data_path, mmap_mode="r")
        exp = (self.meta["n_subjects_slots"], FM.N_CLIPS, len(self.meta["channels"]), FM.N_SAMPLES_TARGET)
        assert tuple(self._data.shape) == exp, f"shape {self._data.shape} != expected {exp}"
        assert self._data.dtype == np.float16, self._data.dtype
        assert self.meta["fs"] == self.fs, self.meta["fs"]
        assert self.meta["clip_labels"] == FM.CLIP_LABELS, "clip-to-category map differs from the verified one"
        return self

    def _locate_meta(self) -> Path:
        if self.root is not None:
            cands = [self.root / "meta.json", self.root / "faced" / "meta.json"]
            cands += list(self.root.rglob("meta.json"))
        else:
            cands = runtime.find_all("meta.json")
        for c in cands:
            if c.exists():
                try:
                    m = json.loads(c.read_text())
                except Exception:
                    continue
                if m.get("dataset") == "FACED" and (c.parent / self.DATA_FILE).exists():
                    return c
        raise FileNotFoundError(
            "FACED package not found: a folder with meta.json (dataset=FACED) and "
            f"{self.DATA_FILE} is needed. On Kaggle, attach the dataset with the packed data as input.")

    # ---------------------------------------------------------------- interface
    def subjects(self) -> list[int]:
        return list(self.meta["subjects_present"])

    def stimuli(self) -> list[int]:
        return list(range(FM.N_CLIPS))

    def labels(self, task: str) -> np.ndarray:
        return task_labels(task, self.meta["clip_labels"], self.meta["clip_valence"])

    def task_clips(self, task: str) -> list[int]:
        lab = self.labels(task)
        return [c for c in self.stimuli() if lab[c] >= 0]

    def channel_names(self) -> list[str]:
        return list(self.meta["channels"])

    def channel_indices(self, names) -> list[int]:
        chans = [FM.canonical_channel(c) for c in self.channel_names()]
        idx = []
        for n in names:
            n = FM.canonical_channel(n)
            assert n in chans, f"channel {n} is not in FACED ({chans})"
            idx.append(chans.index(n))
        return idx

    def trials(self, subjects, clips=None, channels=None, band=None, scale=None, dtype=np.float32):
        """Array (n_subjects, n_clips, n_channels, n_samples), optionally band-filtered."""
        subjects = list(subjects)
        clips = self.stimuli() if clips is None else list(clips)
        scale = self.default_scale if scale is None else scale
        missing = set(subjects) - set(self.subjects())
        assert not missing, f"subjects missing from the package: {sorted(missing)}"
        if self.synthetic:
            arr = np.stack([np.stack([synthetic_trial(s, c) for c in clips]) for s in subjects])
            if band is not None:
                from .filters import bandpass
                arr = bandpass(arr, band, self.fs)
        else:
            src = self._banded(band) if band is not None else self._data
            arr = np.asarray(src[np.asarray(subjects)][:, clips], dtype=np.float32)
        if channels is not None:
            arr = arr[:, :, list(channels)]
        if not np.isfinite(arr).all():
            bad = sorted({int(subjects[i]) for i in np.where(~np.isfinite(arr).all(axis=(1, 2, 3)))[0]})
            raise FloatingPointError(f"non-finite values in the data (band={band}) for subjects {bad}")
        if scale != 1.0:
            arr = arr * np.float32(scale)
        return arr.astype(dtype, copy=False)

    def _banded(self, band):
        """Filtered copy of the whole dataset, computed once and cached on disk."""
        key = tuple(float(b) for b in band)
        if key in self._band_cache:
            return self._band_cache[key]
        from .filters import bandpass
        cache_dir = self.cache_dir or runtime.cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.md5(json.dumps([key, self.meta.get("checksum_data"), "v2"]).encode()).hexdigest()[:8]
        path = cache_dir / f"faced_bp{key[0]:g}-{key[1]:g}_{tag}_f16.npy"
        if not path.exists():
            print(f"[filters] band {key} Hz on the whole dataset -> {path.name}")
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")   # two workers never collide
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=self._data.shape)
            present = set(self.subjects())
            for s in range(self._data.shape[0]):
                if s in present:
                    y = bandpass(np.asarray(self._data[s], dtype=np.float32), key, self.fs)
                    n_sat = int((np.abs(y) > F16_SAT).sum())
                    if n_sat:  # filtering samples that were already clipped can leave the float16 range
                        print(f"[filters] sub{s:03d}: {n_sat} filtered samples beyond +-{F16_SAT:.0f}, clipped")
                    out[s] = np.clip(y, -F16_SAT, F16_SAT).astype(np.float16)
                else:
                    out[s] = np.nan
            out.flush()
            del out
            os.replace(tmp, path)
        self._band_cache[key] = np.load(path, mmap_mode="r")
        return self._band_cache[key]


# ---------------------------------------------------------------- synthetic data
def synthetic_meta(n_subjects: int = FM.N_SUBJECTS) -> dict:
    return {"dataset": "FACED", "synthetic": True, "fs": FM.FS_TARGET, "channels": FM.CHANNELS,
            "clip_labels": FM.CLIP_LABELS, "clip_valence": FM.CLIP_VALENCE,
            "categories": FM.CATEGORIES, "subjects_present": list(range(n_subjects)),
            "n_subjects_slots": n_subjects, "missing": []}


def synthetic_trial(subject: int, clip: int, n_samples: int = FM.N_SAMPLES_TARGET, fs: int = FM.FS_TARGET):
    """Deterministic synthetic trial in microvolts: 1/f noise, a rhythm that depends on the category,
    a signature of the clip and per-channel gains of the subject (so that alignment has something to do)."""
    rng = np.random.default_rng(subject * 1000 + clip)
    n_ch = len(FM.CHANNELS)
    white = rng.standard_normal((n_ch, n_samples)).astype(np.float32)
    f = np.fft.rfftfreq(n_samples, 1 / fs)
    spec = np.fft.rfft(white, axis=-1) / np.maximum(f, 1.0) ** 0.5
    x = np.fft.irfft(spec, n=n_samples, axis=-1).astype(np.float32) * 10
    t = np.arange(n_samples) / fs
    lab = FM.CLIP_LABELS[clip]
    srng = np.random.default_rng(10_000 + subject)
    gains = srng.uniform(0.5, 2.0, n_ch).astype(np.float32)
    phase = rng.uniform(0, 2 * np.pi)
    freq = 6.0 + 2.5 * lab
    chans = np.arange(lab % 4, n_ch, 4)
    x[chans] += 6.0 * np.sin(2 * np.pi * freq * t + phase).astype(np.float32)
    crng = np.random.default_rng(50_000 + clip)
    x += (crng.standard_normal((n_ch, 1)) * 2.0 * np.sin(2 * np.pi * (3 + clip * 0.5) * t)).astype(np.float32)
    return x * gains[:, None]
