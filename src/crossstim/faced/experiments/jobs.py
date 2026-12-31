"""Jobs and their state on disk.

A job is one training or fitting run, identified by configuration, protocol, fold, seed, task and variant
(band filter, removed channels, permuted labels, size-matched draw). The state directory records which jobs
are completed, so an interrupted session resumes from the first job not yet done, and two GPU workers can
share the same plan through lock files.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import runtime

DONE_STATUSES = {"completed", "early_stopped"}


@dataclass
class Job:
    kind: str                       # train | hpo | select
    config: str
    protocol: str = "split_fm"
    fold: int = 0
    seed: int = 0
    task: str = "emo9"
    band: list | None = None        # e.g. [4, 30]
    drop: str | None = None         # border8 | frontal4 | temporal4 | rand8_d{k} | rand4_d{k}
    perm: int | None = None         # index of the permuted clip-to-label map
    draw: int | None = None         # draw of the per-subject clip subsets (size-matched protocols)
    n_trials: int = 0               # hpo: number of trials
    shard: int = 0                  # hpo: several workers on the same study
    n_perm: int = 0                 # classical features: permuted refits inside the job
    overrides: dict = field(default_factory=dict)
    depends_on: list = field(default_factory=list)
    est_min: float = 0.0            # prior estimate of the duration, minutes

    @property
    def variant(self) -> str:
        parts = []
        if self.band:
            parts.append(f"bp{self.band[0]:g}-{self.band[1]:g}")
        if self.drop:
            parts.append("no" + self.drop.replace("_", ""))
        if self.draw is not None:
            parts.append(f"draw{self.draw}")
        if self.perm is not None:
            parts.append(f"perm{self.perm}")
        if self.overrides.get("tag"):
            parts.append(self.overrides["tag"])
        return "_".join(parts) or "base"

    @property
    def job_id(self) -> str:
        if self.kind == "hpo":
            return f"hpo__{self.config}__shard{self.shard}"
        if self.kind == "select":
            return f"select__{self.config}"
        return f"{self.config}__{self.protocol}__f{self.fold}__s{self.seed}__{self.task}__{self.variant}"

    def to_dict(self):
        d = asdict(self)
        d["job_id"] = self.job_id
        return d

    @staticmethod
    def from_dict(d):
        return Job(**{k: v for k, v in d.items() if k != "job_id"})


def save_plan(jobs: list[Job], path: Path) -> None:
    ids = [j.job_id for j in jobs]
    dup = {i for i in ids if ids.count(i) > 1}
    assert not dup, f"duplicate jobs: {dup}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([j.to_dict() for j in jobs], indent=1))


def load_plan(path: Path) -> list[Job]:
    return [Job.from_dict(d) for d in json.loads(Path(path).read_text())]


def done_status() -> dict[str, dict]:
    """Last useful record of every job: a completed run is never replaced by a later failure."""
    out = {}
    for f in (runtime.state_dir() / "done").glob("*.jsonl"):
        for r in runtime.read_jsonl(f):
            prev = out.get(r["job_id"])
            if prev is None or prev["status"] not in DONE_STATUSES:
                out[r["job_id"]] = r
    return out


def mark(job: Job, status: str, worker: str, minutes: float, extra: dict | None = None) -> None:
    rec = {"job_id": job.job_id, "status": status, "worker": worker, "minutes": round(minutes, 2),
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "t": time.time(), **(extra or {})}
    with open(runtime.state_dir() / "done" / f"done_{worker}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def try_claim(job: Job, worker: str) -> bool:
    p = runtime.state_dir() / "locks" / f"{job.job_id}.lock"
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, worker.encode())
    os.close(fd)
    return True


def release(job: Job) -> None:
    (runtime.state_dir() / "locks" / f"{job.job_id}.lock").unlink(missing_ok=True)


def is_locked(job: Job) -> bool:
    return (runtime.state_dir() / "locks" / f"{job.job_id}.lock").exists()
