"""Pack the preprocessed release of FACED (Synapse syn50614194, folder Processed_data) into one array.

    python scripts/faced/pack_faced.py --src /path/to/Processed_data --out data/faced

Writes to --out:
  faced_200hz_f16.npy   (123, 28, 32, 6000) float16, about 1.3 GB, in microvolts (the scale /100 is applied by
                        the loader)
  meta.json             channels, labels, clip map, subjects present, amplitude statistics
  checksums.json        sha256 of the written files and of the source .pkl files

Resampling from 250 to 200 Hz uses ``scipy.signal.resample`` on the whole 30 s segment, as the official
preprocessing script of CBraMod (preprocessing/preprocessing_faced.py). Samples whose absolute value exceeds
65,000 microvolts cannot be stored in float16; they are clipped and listed in meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np
from scipy import signal

from crossstim.faced import meta as FM

F16_MAX = 65000.0  # float16 reaches 65504


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pkl(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    if isinstance(obj, dict):
        keys = [k for k, v in obj.items() if isinstance(v, np.ndarray)]
        assert len(keys) == 1, f"{path.name}: dict with keys {list(obj)}; one array expected"
        obj = obj[keys[0]]
    arr = np.asarray(obj)
    assert arr.shape == (FM.N_CLIPS, len(FM.CHANNELS), FM.N_SAMPLES_PROCESSED), \
        f"{path.name}: shape {arr.shape}, expected (28, 32, 7500)"
    assert np.isfinite(arr).all(), f"{path.name}: non-finite values"
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Processed_data folder with sub000.pkl ... sub122.pkl")
    ap.add_argument("--out", default="data/faced")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {int(re.match(r"sub(\d+)\.pkl$", p.name).group(1)): p
             for p in sorted(src.glob("sub*.pkl")) if re.match(r"sub(\d+)\.pkl$", p.name)}
    assert files, f"no subXXX.pkl in {src}"
    n_slots = max(FM.N_SUBJECTS, max(files) + 1)
    missing = [s for s in range(n_slots) if s not in files]
    if missing:
        print(f"missing subjects {missing}: their slots are filled with NaN and listed in meta.json")

    data_path = out / "faced_200hz_f16.npy"
    X = np.lib.format.open_memmap(data_path, mode="w+", dtype=np.float16,
                                  shape=(n_slots, FM.N_CLIPS, len(FM.CHANNELS), FM.N_SAMPLES_TARGET))
    stats, src_hash, saturated = {}, {}, {}
    t0 = time.time()
    for s in range(n_slots):
        if s not in files:
            X[s] = np.nan
            continue
        arr = load_pkl(files[s])
        r = signal.resample(arr.astype(np.float64), FM.N_SAMPLES_TARGET, axis=-1)
        mx = float(np.abs(r).max())
        over = np.abs(r) > F16_MAX
        n_sat = int(over.sum())
        if n_sat:
            bad = sorted({(int(c), FM.CHANNELS[int(ch)]) for c, ch, _ in zip(*np.where(over))})
            print(f"  sub{s:03d}: {n_sat} samples beyond +-{F16_MAX:.0f} uV (max {mx:.0f}) clipped; (clip, channel): {bad[:10]}")
            r = np.clip(r, -F16_MAX, F16_MAX)
            saturated[f"sub{s:03d}"] = {"n_samples": n_sat, "max_abs": mx, "clip_channel": bad}
        X[s] = r.astype(np.float16)
        stats[s] = {"std": float(arr.std()), "max_abs": float(np.abs(arr).max()), "n_saturated": n_sat}
        src_hash[f"sub{s:03d}.pkl"] = sha256(files[s])
        if s % 10 == 0:
            print(f"  sub{s:03d}: std {stats[s]['std']:.2f} uV, max {stats[s]['max_abs']:.1f} ({time.time() - t0:.0f}s)")
    X.flush()
    del X
    stds = [stats[s]["std"] if s in stats else None for s in range(n_slots)]
    meta = {
        "dataset": "FACED", "version": 1, "created": time.strftime("%Y-%m-%d %H:%M"),
        "source": "Synapse syn50614194, Processed_data (last 30 s, 0.05-47 Hz, ocular ICA, common average)",
        "fs": FM.FS_TARGET, "fs_source": FM.FS_PROCESSED, "resample_method": "fft",
        "shape": [n_slots, FM.N_CLIPS, len(FM.CHANNELS), FM.N_SAMPLES_TARGET], "dtype": "float16",
        "units": "microvolt", "loader_scale_cbramod": 0.01, "channels": FM.CHANNELS,
        "clip_labels": FM.CLIP_LABELS, "clip_valence": FM.CLIP_VALENCE, "categories": FM.CATEGORIES,
        "clip_index_in_category": FM.clip_index_in_category(),
        "subjects_present": sorted(files), "missing": missing, "n_subjects_slots": n_slots,
        "per_subject_std": stds, "per_subject_stats": {f"sub{s:03d}": v for s, v in stats.items()},
        "saturated_f16": saturated, "saturation_threshold_uv": F16_MAX,
    }
    meta["checksum_data"] = sha256(data_path)
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=1))
    checks = {"faced_200hz_f16.npy": meta["checksum_data"], "meta.json": sha256(meta_path), "sources": src_hash}
    (out / "checksums.json").write_text(json.dumps(checks, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
