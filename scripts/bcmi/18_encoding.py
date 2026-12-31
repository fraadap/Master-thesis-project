"""Encoding of the shared response from the music (thesis section on encoding and pretrained representations).

Steps:

- ``ceiling``: identification ceiling from the response of the other listeners, on the development pieces;
- ``final``: the two final models (``overall``, ``interpretable``), fitted on the development pieces and scored once
  on the 68 held-out pieces;
- ``check``: injected signal of known strength for one representation (one fold seed);
- ``cv``: cross-validated encoding of one representation (3 fold seeds), with the held-out predictions saved;
- ``table``: table of the representations and paired differences, from the saved predictions of the
  representations that passed the check;
- ``diagnose``: statistics of the layer outputs of CBraMod and LaBraM, pretrained and with random weights, on a
  fixed sample of windows.

Usage:
    python scripts/bcmi/18_encoding.py ceiling
    python scripts/bcmi/18_encoding.py final
    python scripts/bcmi/18_encoding.py check --rep labram_L12
    python scripts/bcmi/18_encoding.py cv --rep labram_L12
    python scripts/bcmi/18_encoding.py table
    python scripts/bcmi/18_encoding.py diagnose --labram <labram-base.pth> --cbramod <pretrained_weights.pth>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crossstim.bcmi import paths
from crossstim.bcmi.encoding import comparison as cmp
from crossstim.bcmi.encoding import data as wd
from crossstim.bcmi.encoding import final as fin
from crossstim.bcmi.encoding import foundation as fm
from crossstim.bcmi.encoding.extraction import input_file

DIAGNOSIS_RUNS = ["calibration_sub-01_run1", "calibration_sub-07_run2", "training_sub-08_ses-3_run1",
                  "training_sub-12_ses-2_run3"]


def checks() -> dict:
    f = paths.reports("encoding", "checks.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def diagnose(weights: dict[str, Path], device: str) -> pd.DataFrame:
    """Layer statistics on 16 windows of each of 4 runs, split in halves of 5 s (128 inputs)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for kind in ("cbramod", "cbramod_random", "labram", "labram_random"):
        src = "labram" if kind.startswith("labram") else "cbramod"
        xs, names = [], None
        for r in DIAGNOSIS_RUNS:
            z = np.load(input_file(src, r), allow_pickle=False)
            names = json.loads(str(z["ch_names"]))
            w = torch.as_tensor(z["windows"][:16])
            xs.append(torch.cat([w[..., :1000], w[..., 1000:]]))
        x = torch.cat(xs)
        m = fm.build(kind, x.shape[1], weights.get(src)).to(device)
        for layer, out in fm.layer_outputs(m, kind, x.to(device), names).items():
            rows.append({"model": kind, "layer": layer, "n_windows": int(x.shape[0]), **fm.output_statistics(out)})
        del m
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ceiling", "final", "check", "cv", "table", "diagnose"])
    ap.add_argument("--rep", choices=list(cmp.REPRESENTATIONS))
    ap.add_argument("--labram", type=Path)
    ap.add_argument("--cbramod", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.step == "diagnose":
        df = diagnose({"labram": a.labram, "cbramod": a.cbramod}, a.device)
        df.to_csv(paths.reports("encoding", "layer_statistics.csv"), index=False)
        print(df[df.layer.isin(["embedding", "block1", "block6", "block12"])].to_string(index=False))
        return
    if a.step == "table":
        preds = {k: torch.load(paths.derived("encoding", "predictions", f"{k}.pt"), weights_only=False)
                 for k in cmp.REPRESENTATIONS if paths.derived("encoding", "predictions", f"{k}.pt").exists()}
        passed = {k: v["pass"] for k, v in checks().items()}
        table, diffs = cmp.summary(preds, passed)
        table.to_csv(paths.reports("encoding", "representations.csv"), index=False)
        diffs.to_csv(paths.reports("encoding", "representation_differences.csv"), index=False)
        print(table.round(4).to_string(index=False))
        print(diffs.round(4).to_string(index=False))
        return
    idx = wd.index()
    p_final = pd.read_parquet(paths.derived("music", "p_final.parquet"))
    if a.step == "ceiling":
        c = fin.ceiling(idx)
        paths.reports("encoding", "ceiling.json").write_text(json.dumps(c, indent=1, default=float) + "\n", encoding="utf-8")
        print(f"identification ceiling, median over participants: {c['identification_median']:.4f}")
    elif a.step == "final":
        tab = pd.concat([fin.evaluate(name, idx, p_final) for name in fin.MODELS])
        tab.to_csv(paths.reports("encoding", "final_per_subject_seed.csv"), index=False)
        s = fin.test_summary(tab)
        paths.reports("encoding", "final_summary.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(s, indent=1))
    elif a.step == "check":
        res = cmp.cv_encode(a.rep, idx, p_final, seeds=(0,), check=True)
        med, p, ok = cmp.check_passes(res["per_subject"])
        allc = checks()
        allc[a.rep] = {"median": med, "p": p, "pass": ok}
        paths.reports("encoding", "checks.json").write_text(json.dumps(allc, indent=1) + "\n", encoding="utf-8")
        print(f"{a.rep}: injected signal, median 2AFC {med:.4f}, p {p:.5f}, {'passed' if ok else 'not passed'}")
    else:
        if not checks().get(a.rep, {}).get("pass"):
            raise SystemExit(f"{a.rep}: run and pass the injected-signal check first")
        res = cmp.cv_encode(a.rep, idx, p_final)
        torch.save({k: res[k] for k in ("folds", "subject_of_row", "audio")}, paths.derived("encoding", "predictions", f"{a.rep}.pt"))
        res["per_subject"].to_csv(paths.reports("encoding", "cv", f"{a.rep}_per_subject.csv"))
        print(f"{a.rep}: median 2AFC {res['per_subject'].afc.median():.4f}")


if __name__ == "__main__":
    main()
