"""Download the pretrained weights of CBraMod, record their sha256 and check that they load with strict=True.

    python scripts/faced/fetch_cbramod_weights.py --out data/weights
    python scripts/faced/fetch_cbramod_weights.py --file /path/to/pretrained_weights.pth --out data/weights

The weights come from the official repository of the authors (https://huggingface.co/weighting666/CBraMod,
file pretrained_weights.pth). The braindecode re-hosting uses different parameter names and is rejected.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

URLS = ["https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/weights")
    ap.add_argument("--file", default=None, help="weights already downloaded by hand")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "cbramod_pretrained.pth"
    if a.file:
        shutil.copy2(a.file, dst)
        source = str(a.file)
    else:
        source = None
        for url in URLS:
            try:
                print(f"downloading {url} ...")
                urllib.request.urlretrieve(url, dst)
                source = url
                break
            except Exception as e:
                print(f"  failed: {e}")
        if source is None:
            sys.exit("Download failed: download pretrained_weights.pth by hand and run again with --file.")
    from crossstim.faced.models.cbramod import CBraModClassifier, sha256
    m = CBraModClassifier(32, 2000, 9, pretrained_path=dst)
    info = {"sha256": sha256(dst), "source": source, "size_mb": round(dst.stat().st_size / 2**20, 2),
            "n_tensors": m.pretrained_info["n_tensors"]}
    (out / "cbramod_pretrained.sha256.json").write_text(json.dumps(info, indent=1))
    print(f"weights loaded with strict=True: {info}")


if __name__ == "__main__":
    main()
