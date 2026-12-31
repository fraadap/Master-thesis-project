"""Execution of a plan of jobs, with one worker per GPU.

    python -m crossstim.faced.experiments.worker --plan plan.json --gpus auto
    python -m crossstim.faced.experiments.worker --plan plan.json --synthetic --gpus none

Workers share the plan through the state directory: each one claims the next job whose dependencies are
complete, skips the jobs that would not end before the time limit of the session, and stops cleanly when the
time is nearly over; the interrupted job resumes from its checkpoint in the next session. With
``--cpu-workers`` extra processes run the classical-feature jobs while the GPU workers run the networks.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

from .. import runtime


def _n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def _job_kind(job) -> str:
    if job.kind != "train":
        return "neural"
    from .registry import get_config
    return "cpu" if get_config(job.config).family in ("features", "const") else "neural"


def _needs_gpu(job) -> bool:
    """Jobs that are not practical on a CPU: neural networks and Optuna studies (except smoke tests)."""
    if job.overrides.get("max_subjects"):
        return False
    return job.kind == "hpo" or (job.kind == "train" and _job_kind(job) == "neural")


def empirical_minutes() -> dict:
    """Median duration of the completed jobs for each (configuration, protocol), also from earlier sessions."""
    from .jobs import DONE_STATUSES, done_status
    acc: dict = {}
    for jid, r in done_status().items():
        parts = jid.split("__")
        if r["status"] in DONE_STATUSES and len(parts) >= 5 and r.get("minutes"):
            acc.setdefault((parts[0], parts[1]), []).append(float(r["minutes"]))
    return {k: float(np.median(v)) for k, v in acc.items() if len(v) >= 2}


PROTOCOL_FACTOR = {"split_fm": 1.0, "split_fm_lco": 0.75, "lnso10": 1.35, "lnso10_lco": 1.0,
                   "split_fm_sizematched": 0.75, "lnso10_sizematched": 1.0, "split_fm_within": 1.2}


def estimate_job(job, empirical: dict | None = None) -> float:
    """Expected duration in minutes: the median of the completed jobs of the same kind when available,
    otherwise the prior estimate of the plan or a default per family."""
    if empirical and job.kind == "train" and not job.overrides.get("max_subjects"):
        e = empirical.get((job.config, job.protocol)) \
            or empirical.get((job.config, job.protocol.replace("_sizematched", "_lco"))) \
            or empirical.get((job.config, "split_fm"))
        if e is not None:
            return 1.2 * e
    if job.kind == "train" and job.est_min:
        return float(job.est_min)
    if job.kind == "select" or job.overrides.get("max_subjects"):
        return 2.0
    if job.kind == "hpo":
        return 10.0                                   # one trial; Optuna checks the time before each trial
    from .registry import get_config
    cfg = get_config(job.config)
    if cfg.family == "const":
        return 0.5
    if cfg.family == "features":
        return 3.0 + 0.04 * job.n_perm
    return 15.0 * PROTOCOL_FACTOR.get(job.protocol, 1.0) + (3.0 if cfg.tta_bnalpha else 0.0)


def find_cbramod_weights():
    for name in ("cbramod_pretrained.pth", "pretrained_weights.pth"):
        wp = runtime.find_file(name)
        if wp:
            return wp
    return None


def worker_loop(plan_path: str, worker: str, synthetic: bool, device: str) -> None:
    from ..data import FacedAdapter
    from .jobs import DONE_STATUSES, done_status, is_locked, load_plan, mark, release, try_claim
    from .runner import Context, run_job

    jobs = load_plan(plan_path)
    only = os.environ.get("FACED_WORKER_ONLY")      # "neural" or "cpu" when CPU workers are running
    if only:
        jobs = [j for j in jobs if _job_kind(j) == only]
    guard = runtime.TimeGuard()
    adapter = FacedAdapter(synthetic=synthetic, synth_subjects=123).load()
    wp = find_cbramod_weights()
    log_path = runtime.state_dir() / "logs" / f"{worker}.log"

    def log(msg):
        line = f"[{worker} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    ctx = Context(adapter, device=device, worker=worker, guard=guard, log=log, weights_path=wp)
    failed, skipped_time = set(), set()
    log(f"start: code {runtime.code_version()}, {len(jobs)} jobs in the plan, device={device}, "
        f"CBraMod weights={'yes' if wp else 'no'}, remaining time {guard.remaining_min():.0f} min")
    while True:
        done = done_status()
        emp = empirical_minutes()
        ok = {k for k, v in done.items() if v["status"] in DONE_STATUSES}
        # jobs failed in this session, also by another worker, are not retried now
        failed |= {k for k, v in done.items() if v["status"] == "failed" and v.get("t", 0) >= guard.t0}
        pending = [j for j in jobs if j.job_id not in ok and j.job_id not in failed and j.job_id not in skipped_time]
        if not pending:
            log("plan completed")
            break
        started = False
        waiting = False
        for j in pending:
            if any(d not in ok for d in j.depends_on):
                if any(d in failed for d in j.depends_on):
                    continue
                waiting = True
                continue
            if is_locked(j):
                waiting = True
                continue
            est = estimate_job(j, emp)
            if not guard.can_start(est):
                skipped_time.add(j.job_id)
                log(f"skip {j.job_id}: estimate {est:.0f} min > remaining {guard.remaining_min():.0f} min")
                continue
            disk = runtime.disk_status()
            if not disk["ok"]:
                log(f"not enough disk space ({disk}): stopping so that the session output is saved")
                return
            if not try_claim(j, worker):
                continue
            started = True
            t0 = time.time()
            log(f"START {j.job_id} (estimate {est:.0f} min)")
            try:
                status = run_job(j, ctx)
            except Exception as e:
                status = "failed"
                failed.add(j.job_id)
                log(f"ERROR {j.job_id}: {e!r}\n{traceback.format_exc()}")
                for ck in (runtime.state_dir() / "ckpt").glob(f"{j.job_id}.pt*"):
                    ck.unlink(missing_ok=True)   # checkpoint of the failed job, about 1 GB for REVE
                if "out of memory" in repr(e).lower():
                    import torch
                    torch.cuda.empty_cache()
                mark(j, "failed", worker, (time.time() - t0) / 60, {"error": repr(e)[:500]})
            else:
                mark(j, status, worker, (time.time() - t0) / 60)
                log(f"END {j.job_id}: {status} in {(time.time() - t0) / 60:.1f} min")
            finally:
                release(j)
            if status == "interrupted":
                log("session time nearly over: stopping (the job resumes from its checkpoint)")
                return
            break
        if not started:
            if waiting and not guard.must_stop():
                time.sleep(20)
                continue
            log("no other job can run in this session")
            break


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--gpus", default="auto", help="auto | none | 0,1")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--worker", default=None, help="(internal) worker id")
    ap.add_argument("--cpu-workers", type=int, default=0,
                    help="extra workers for the classical features (the GPU workers then run only the networks)")
    a = ap.parse_args(argv)
    os.environ.setdefault("FACED_T0", str(time.time()))
    if a.synthetic:
        os.environ["FACED_SYNTHETIC"] = "1"
    synthetic = a.synthetic or os.environ.get("FACED_SYNTHETIC") == "1"

    if a.worker is not None:  # worker process
        worker_loop(a.plan, a.worker, synthetic, "cuda" if _n_gpus() > 0 else "cpu")
        return

    runtime.clear_locks()
    from .hpo import fail_stale_trials
    fail_stale_trials()
    gpus = list(range(_n_gpus())) if a.gpus == "auto" else ([] if a.gpus == "none" else [int(g) for g in a.gpus.split(",")])
    if not gpus and runtime.on_kaggle() and not synthetic and os.environ.get("FACED_ALLOW_CPU") != "1":
        from .jobs import load_plan
        need = [j.job_id for j in load_plan(a.plan) if _needs_gpu(j)]
        if need:
            print(f"No GPU in this session, but the plan contains {len(need)} jobs that need one "
                  f"(e.g. {need[0]}). Select a GPU accelerator and run the notebook again.", flush=True)
            sys.exit(2)
    if len(gpus) <= 1 and not a.cpu_workers:
        if gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        worker_loop(a.plan, "w0", synthetic, "cuda" if gpus else "cpu")
        return
    slots = [(f"w{g}", {"CUDA_VISIBLE_DEVICES": str(g)}) for g in gpus]
    if a.cpu_workers:
        slots = [(w, {**e, "FACED_WORKER_ONLY": "neural"}) for w, e in slots]
        slots += [(f"c{k}", {"CUDA_VISIBLE_DEVICES": "", "FACED_WORKER_ONLY": "cpu", "OMP_NUM_THREADS": "1",
                             "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}) for k in range(a.cpu_workers)]
    procs = []
    for wname, extra in slots:
        env = dict(os.environ, **extra)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        cmd = [sys.executable, "-u", "-m", "crossstim.faced.experiments.worker", "--plan", a.plan, "--worker", wname]
        if synthetic:
            cmd.append("--synthetic")
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        time.sleep(5)  # staggered start (job claims, data loading)

    def pump(p):
        for line in p.stdout:
            print(line, end="", flush=True)

    threads = [threading.Thread(target=pump, args=(p,), daemon=True) for p in procs]
    for t in threads:
        t.start()
    for p in procs:
        p.wait()
    for t in threads:
        t.join(timeout=5)


if __name__ == "__main__":
    main()
