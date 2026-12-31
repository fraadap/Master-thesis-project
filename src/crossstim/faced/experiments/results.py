"""Results of the current session: rows and job records in the state directory, and the result archive."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from .. import runtime


def load_rows() -> pd.DataFrame:
    from ..analysis.load import load_results
    return load_results([runtime.state_dir()])[0]


def load_jobs() -> list[dict]:
    from ..analysis.load import load_results
    return load_results([runtime.state_dir()])[1]


def make_archive(run_name: str) -> Path:
    """Zip archive of the results of the session (rows, job records, selected hyperparameters, logs, Optuna
    studies, ratings table and saved predictions), to be attached as input to the analysis notebook."""
    st = runtime.state_dir()
    out = runtime.working_dir() / f"results_{run_name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("results", "done", "hpo_best", "logs", "optuna", "selfreport"):
            for f in (st / sub).rglob("*"):
                if f.is_file():
                    z.write(f, f"{runtime.STATE_DIRNAME}/{f.relative_to(st)}")
        for f in [*(st / "artifacts" / "preds").glob("*.npz"), *(st / "artifacts" / "srpreds").glob("*.npz")]:
            z.write(f, f"{runtime.STATE_DIRNAME}/{f.relative_to(st)}")
    print(f"[archive] {out} ({out.stat().st_size / 2**20:.1f} MB)")
    return out
