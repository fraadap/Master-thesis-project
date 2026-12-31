"""Inputs of the encoding: windows for the foundation models, representations of the EEG and features of the music.

Steps, in this order:

1. ``inputs``: windows of 10 s of every run with a presentation, for REVE, LaBraM and CBraMod
   (:func:`crossstim.bcmi.encoding.inputs.build_inputs`; needs the ICA of the 28-channel montage of step 03);
2. ``reve``: REVE-Base tokens, pretrained (layers 10 and 22) or with random weights (seed 1, layer 22);
3. ``fm``: LaBraM-Base and CBraMod tokens (layers 6 and 12) on the grid of the REVE tokens;
4. ``slow``: the slow EEG between 1 and 4 Hz;
5. ``music``: offsets of the copies of every piece and the features of the music per window (MERT-95M, dynamic
   parameters, envelope).

The weights of the models are not part of the repository: REVE-Base and its position bank from Hugging Face
(``brain-bzh/reve-base``, ``brain-bzh/reve-positions``), LaBraM-Base from the repository of its authors, CBraMod from
``weighting666/CBraMod``, MERT from ``m-a-p/MERT-v1-95M``.

Usage:
    python scripts/bcmi/17_encoding_inputs.py inputs
    python scripts/bcmi/17_encoding_inputs.py reve --init pretrained --weights <model.safetensors> --bank <dir>
    python scripts/bcmi/17_encoding_inputs.py reve --init random --bank <dir>
    python scripts/bcmi/17_encoding_inputs.py fm --kind labram --weights <labram-base.pth>
    python scripts/bcmi/17_encoding_inputs.py fm --kind cbramod_random
    python scripts/bcmi/17_encoding_inputs.py slow
    python scripts/bcmi/17_encoding_inputs.py music --mert <MERT-v1-95M folder>
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.encoding import data as wd
from crossstim.bcmi.encoding import extraction as ex
from crossstim.bcmi.encoding.foundation import KINDS
from crossstim.bcmi.encoding.inputs import build_inputs


def runs() -> list[str]:
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    return ex.stimulus_runs(wd.presentations(lab, pd.read_parquet(paths.derived("music", "p_final.parquet"))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["inputs", "reve", "fm", "slow", "music"])
    ap.add_argument("--init", choices=["pretrained", "random"], default="pretrained")
    ap.add_argument("--kind", choices=list(KINDS), default="labram")
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--bank", type=Path, help="local copy of brain-bzh/reve-positions")
    ap.add_argument("--mert", type=Path, help="local copy of m-a-p/MERT-v1-95M")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    rs = runs()
    if a.step == "inputs":
        with ProcessPoolExecutor(a.workers) as pool:
            for r in pool.map(build_inputs, rs):
                print(json.dumps(r), flush=True)
    elif a.step == "reve":
        layers = (10, 22) if a.init == "pretrained" else (22,)
        print(ex.reve_tokens(rs, a.init, layers, a.bank, a.weights, a.device))
    elif a.step == "fm":
        print(ex.fm_tokens(rs, a.kind, a.weights, a.device))
    elif a.step == "slow":
        print(f"slow EEG: {ex.slow_eeg(rs)} windows written")
    else:
        idx = wd.index()
        print(wd.build_feature_tables(idx, ("mert95", "e4", "f0extra"), a.mert))


if __name__ == "__main__":
    main()
