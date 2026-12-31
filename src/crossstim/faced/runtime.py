"""Execution environment: Kaggle or local machine, paths, GPUs, session time guard and resumption.

The FACED experiments were run on Kaggle notebooks, whose sessions stop after 12 hours. Every result is
therefore written to a state directory that can be attached as input to the next session, which skips
the completed jobs and resumes the interrupted one from its checkpoint.

Environment variables (all optional):

- ``FACED_WORKING``: working directory (default ``/kaggle/working`` on Kaggle, ``./work`` elsewhere);
- ``FACED_INPUT``: extra input roots, separated by ``os.pathsep``, searched for the data and for the
  state of earlier sessions;
- ``FACED_T0`` and ``FACED_BUDGET_H``: start time and length of the session, used by :class:`TimeGuard`;
- ``FACED_NO_RESTORE=1``: read the attached states without copying them (analysis notebook).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
STATE_DIRNAME = "faced_state"
RUN_FILE = "run.json"
# Subdirectories of the state carried over from one session to the next.
PERSISTENT_SUBDIRS = ["results", "done", "ckpt", "optuna", "hpo_best", "artifacts", "logs", "selfreport"]


def on_kaggle() -> bool:
    return KAGGLE_WORKING.exists() and KAGGLE_INPUT.exists()


def working_dir() -> Path:
    if os.environ.get("FACED_WORKING"):
        p = Path(os.environ["FACED_WORKING"])
    elif on_kaggle():
        p = KAGGLE_WORKING
    else:
        p = Path.cwd() / "work"
    p.mkdir(parents=True, exist_ok=True)
    return p


def input_roots() -> list[Path]:
    roots = []
    if os.environ.get("FACED_INPUT"):
        roots += [Path(p) for p in os.environ["FACED_INPUT"].split(os.pathsep) if p]
    if on_kaggle():
        roots.append(KAGGLE_INPUT)
    return [r for r in roots if r.exists()]


def state_dir() -> Path:
    p = working_dir() / STATE_DIRNAME
    for sub in PERSISTENT_SUBDIRS + ["locks"]:
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    """Recomputable caches (filtered data, features). On Kaggle they live outside ``/kaggle/working``,
    so they do not end up in the saved output of the session."""
    p = Path("/tmp/faced_cache") if on_kaggle() else state_dir() / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _walk(root: Path, max_depth: int):
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        if len(Path(dirpath).parts) - base_depth >= max_depth:
            dirnames[:] = []
        yield dirpath, dirnames, filenames


def find_file(name: str, roots: list[Path] | None = None, max_depth: int = 6) -> Path | None:
    """Recursive search: the nesting of Kaggle datasets is not fixed."""
    roots = roots if roots is not None else input_roots() + [working_dir()]
    for root in roots:
        if not root.exists():
            continue
        for dirpath, _, filenames in _walk(root, max_depth):
            if name in filenames:
                return Path(dirpath) / name
    return None


def find_all(name: str, roots: list[Path] | None = None, max_depth: int = 7) -> list[Path]:
    roots = roots if roots is not None else input_roots()
    return [Path(d) / name for root in roots for d, _, files in _walk(root, max_depth) if name in files]


def find_dir(name: str, roots: list[Path] | None = None, max_depth: int = 7) -> list[Path]:
    roots = roots if roots is not None else input_roots()
    return [Path(d) / name for root in roots for d, dirs, _ in _walk(root, max_depth) if name in dirs]


# /kaggle/working holds 20 GB: below this free space the worker stops, so the session output is saved.
MIN_FREE_GB = 4.0
WORKING_QUOTA_GB = 19.5


def disk_status() -> dict:
    """Free space of the working disk and size of the working directory, in GB."""
    w = working_dir()
    free = shutil.disk_usage(w).free / 2**30
    used = sum(f.stat().st_size for f in w.rglob("*") if f.is_file()) / 2**30
    return {"free_gb": round(free, 2), "used_gb": round(used, 2),
            "ok": free >= MIN_FREE_GB and used <= WORKING_QUOTA_GB - MIN_FREE_GB}


def read_jsonl(path) -> list[dict]:
    """Valid JSON lines of a ``.jsonl`` file; a truncated last line (full disk) is skipped."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[warning] truncated line skipped in {p.name}: {line[:80]}...")
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def set_run_name(name: str) -> None:
    """Tag the current state with the name of the notebook that produces it."""
    write_json(state_dir() / RUN_FILE, {"run": name, "t": time.time()})


def restore_state_from_inputs(run_name: str | None = None, verbose: bool = True) -> dict:
    """Copy into the current state the results, completed jobs, checkpoints and Optuna databases found in
    the states of earlier sessions attached as input. Newer files are not overwritten, and the result
    logs are merged line by line. With ``run_name``, only the states written by the same notebook are
    restored; the others stay read-only inputs."""
    if os.environ.get("FACED_NO_RESTORE") == "1":
        if verbose:
            print("[restore] disabled: attached states are read-only")
        return {}
    dst = state_dir()
    copied: dict = {}
    for src_state in find_dir(STATE_DIRNAME):
        if dst.resolve() == src_state.resolve():
            continue
        run_file = src_state / RUN_FILE
        if run_name and run_file.exists():
            other = json.loads(run_file.read_text()).get("run")
            if other != run_name:
                if verbose:
                    print(f"[restore] {src_state.parent.name}: written by '{other}', kept read-only")
                continue
        for sub in PERSISTENT_SUBDIRS:
            s = src_state / sub
            if not s.exists():
                continue
            for f in s.rglob("*"):
                if not f.is_file() or ".tmp" in f.name:      # partial file of an interrupted save
                    continue
                t = dst / f.relative_to(src_state)
                if t.exists() and t.stat().st_size >= f.stat().st_size and sub not in ("results", "done"):
                    continue
                t.parent.mkdir(parents=True, exist_ok=True)
                if sub in ("results", "done") and t.exists():
                    lines = set(t.read_text().splitlines()) | set(f.read_text().splitlines())
                    t.write_text("\n".join(sorted(x for x in lines if x.strip())) + "\n")
                else:
                    shutil.copy2(f, t)
                copied[sub] = copied.get(sub, 0) + 1
    if verbose:
        print(f"[restore] files recovered from earlier sessions: {copied or 'none'}")
    return copied


def clear_locks() -> None:
    for f in (state_dir() / "locks").glob("*.lock"):
        f.unlink(missing_ok=True)


def gpu_info() -> list[dict]:
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        out = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out.append({"index": i, "name": p.name, "mem_gb": round(p.total_memory / 2**30, 1),
                        "cc": f"{p.major}.{p.minor}"})
        return out
    except Exception:
        return []


def describe_env() -> dict:
    import platform
    info = {"kaggle": on_kaggle(), "python": platform.python_version(), "cpus": os.cpu_count(),
            "gpus": gpu_info(), "working": str(working_dir())}
    for mod in ("torch", "numpy", "scipy", "sklearn", "pandas", "optuna"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def code_version() -> str:
    """Short git hash of the code, or the package version when git is not available."""
    root = Path(__file__).resolve().parents[3]
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        from .. import __version__
        return __version__


class TimeGuard:
    """Stops a Kaggle session cleanly before its 12-hour limit.

    Time zero is read from ``FACED_T0``, set by the notebook at start-up, or taken at construction.
    """

    def __init__(self, budget_hours: float | None = None, margin_min: float = 10.0):
        self.t0 = float(os.environ.get("FACED_T0", time.time()))
        if budget_hours is None:
            budget_hours = float(os.environ.get("FACED_BUDGET_H", 11.0 if on_kaggle() else 1e6))
        self.budget_s = budget_hours * 3600
        self.margin_s = margin_min * 60

    def elapsed_min(self) -> float:
        return (time.time() - self.t0) / 60

    def remaining_min(self) -> float:
        return (self.budget_s - (time.time() - self.t0)) / 60

    def can_start(self, est_minutes: float) -> bool:
        return self.remaining_min() - self.margin_s / 60 > est_minutes * 1.15

    def must_stop(self) -> bool:
        return self.remaining_min() < self.margin_s / 60
