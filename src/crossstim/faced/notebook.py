"""Helpers of the FACED notebooks, which stay short and only choose what to run."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import runtime


def banner(title: str) -> None:
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80, flush=True)


def start(run_name: str, restore: bool = True) -> dict:
    """Start of a notebook: session clock, environment, and resumption from the states attached as input."""
    import time
    os.environ.setdefault("FACED_T0", str(time.time()))
    os.environ.setdefault("FACED_BUDGET_H", "11.3")     # clean stop before the 12-hour limit of Kaggle
    info = runtime.describe_env()
    banner("Environment")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"  code version: {runtime.code_version()}")
    if info["kaggle"] and not info["gpus"]:
        print("  No GPU in this session: only the classical features can run.")
    if restore:
        runtime.restore_state_from_inputs(run_name)
    runtime.set_run_name(run_name)
    return info


def data_check(synthetic: bool = False) -> None:
    """Shape and labels of the data package, channels, amplitudes, and every split with its assertions."""
    import numpy as np

    from . import meta as FM
    from .data import FacedAdapter
    from .splits import PROTOCOLS, make_split, n_folds
    banner("Data package")
    ad = FacedAdapter(synthetic=synthetic).load()
    print(f"  synthetic: {synthetic}; subjects present: {len(ad.subjects())}; missing: {ad.meta.get('missing', [])}")
    print(f"  fs: {ad.fs} Hz; channels ({len(ad.channel_names())}): {ad.channel_names()}")
    print(f"  resampling: {ad.meta.get('resample_method')}; scale in the loader: x{ad.default_scale}")
    idx = FM.clip_index_in_category(ad.meta["clip_labels"])
    for c in ad.stimuli():
        lab = ad.meta["clip_labels"][c]
        print(f"    clip {c:2d}: {FM.CATEGORIES[lab]:<12} valence {ad.meta['clip_valence'][c]:+d} (no. {idx[c] + 1})")
    if not synthetic:
        x = ad.trials([0, 61, 122], [0, 27], scale=1.0)
        print(f"  amplitude (uV) of sub000/061/122: std {[round(float(v), 2) for v in x.std(axis=(1, 2, 3))]}")
        assert np.isfinite(x).all(), "non-finite values in the data"
    for p in PROTOCOLS:
        for f in range(n_folds(p)):
            make_split(p, f, ad.task_clips("emo9"), ad.subjects())
            make_split(p, f, ad.task_clips("val2"), ad.subjects())
    print("  splits: every protocol and fold passes the leakage assertions")


def weights_check() -> None:
    banner("CBraMod weights")
    from .experiments.worker import find_cbramod_weights
    wp = find_cbramod_weights()
    if wp is None:
        print("  weights NOT found: the pretrained CBraMod configurations will fail")
        return
    from .models.cbramod import CBraModClassifier
    m = CBraModClassifier(32, 2000, 9, pretrained_path=wp)
    print(f"  loaded (strict) from {wp}: {m.pretrained_info}")
    exp = runtime.find_file("cbramod_pretrained.sha256.json")
    if exp:
        want = json.loads(exp.read_text()).get("sha256")
        print(f"  expected checksum {want[:16]}..., found {m.pretrained_info['sha256'][:16]}... -> "
              f"{'OK' if want == m.pretrained_info['sha256'] else 'DIFFERENT'}")


def download_reve(token: str | None = None) -> dict:
    """Download the REVE-Base weights (Hugging Face token from the environment or a Kaggle secret)."""
    from .models.reve.weights import download
    if token is None:
        token = os.environ.get("HF_TOKEN")
    if token is None:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None
    banner("REVE weights")
    return download(token)


def run_plan(sections: list[str], name: str, with_hpo: bool = False, gpus: str = "auto", cpu_workers: int = 0,
             synthetic: bool = False) -> Path:
    """Write the plan of the given sections and run it in a subprocess, printing its output."""
    from .experiments.jobs import save_plan
    from .experiments.plans import build_plan
    jobs = build_plan(sections, with_hpo=with_hpo)
    if any(j.task.startswith("sr_") for j in jobs):
        ensure_ratings(synthetic)
    path = runtime.state_dir() / f"plan_{name}.json"
    save_plan(jobs, path)
    banner(f"Plan {name}: {len(jobs)} jobs")
    cmd = [sys.executable, "-u", "-m", "crossstim.faced.experiments.worker", "--plan", str(path), "--gpus", gpus]
    if synthetic:
        cmd.append("--synthetic")
    if cpu_workers:
        cmd += ["--cpu-workers", str(cpu_workers)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ))
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    return path


def ensure_ratings(synthetic: bool = False) -> None:
    from .selfreport.ratings import build_ratings, ratings_dir
    d = ratings_dir()
    if not ((d / "selfreport.parquet").exists() or (d / "selfreport.csv").exists()):
        banner("Ratings table")
        build_ratings(synthetic=synthetic)


def plan_status(path: Path) -> None:
    from .experiments.jobs import DONE_STATUSES, done_status, load_plan
    jobs = load_plan(path)
    done = done_status()
    n_ok = sum(done.get(j.job_id, {}).get("status") in DONE_STATUSES for j in jobs)
    n_fail = sum(done.get(j.job_id, {}).get("status") == "failed" for j in jobs)
    banner(f"Plan status: {n_ok}/{len(jobs)} completed, {n_fail} failed")
    for j in jobs:
        if done.get(j.job_id, {}).get("status") == "failed":
            print(f"  FAILED {j.job_id}: {done[j.job_id].get('error', '')[:300]}")
    rest = [j.job_id for j in jobs if done.get(j.job_id, {}).get("status") not in DONE_STATUSES]
    if rest:
        print(f"  to do ({len(rest)}): " + ", ".join(rest[:15]) + (" ..." if len(rest) > 15 else ""))
        print("  To continue, run the notebook again with the output of this session attached as input.")


def finish(run_name: str) -> Path:
    """Summary table of the results of the session and archive of the results."""
    from .analysis.load import summarize
    from .experiments.results import load_rows, make_archive
    df = load_rows()
    if len(df):
        s = summarize(df)
        s = s[~(s.test_condition.astype(str).str.startswith("tk") & s.protocol.isin(["split_fm", "lnso10"]))]
        banner("Results of the session")
        cols = ["config", "protocol", "task", "variant", "test_condition", "n_subjects", "n_seeds", "ba_win", "ba_trial"]
        print(s[cols].sort_values(cols[:5]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSession time: {runtime.TimeGuard().elapsed_min():.0f} min")
    return make_archive(run_name)
