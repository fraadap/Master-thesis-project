"""Official REVE recipe (``src/dt.py`` of the authors' repository, commit 06a7059a).

- Two phases in the same run: linear probing (frozen encoder; the head and the ``cls`` query are trained),
  then fine-tuning of the whole network, starting from the last weights of linear probing (``dt.py`` does
  not reload the best checkpoint between the phases).
- For each phase: a new StableAdamW (betas 0.92/0.999, eps 1e-9, weight decay 0.01, no parameter groups),
  exponential warm-up per step, lr = lr_max * (10^(step/total) - 1) / 9, and ReduceLROnPlateau (max,
  factor 0.5, patience 6) stepped once per epoch after the warm-up epochs.
- Mixup: one lambda ~ U(0, 1) and one permutation per batch; loss = lambda CE(y) + (1 - lambda) CE(y[perm]),
  cross-entropy without weights or label smoothing.
- Batches of 64 are split into micro-batches of 32 with gradient accumulation, because full fine-tuning with
  batches of 64 does not fit on a T4. Mixup is drawn on the whole batch and the loss of every micro-batch is
  weighted by its share of the batch, so the gradient equals the one of the whole batch (the model has no
  batch normalization).
- Gradient clipping at norm 2.0 on all parameters, float16 autocast, gradient scaler off as in the official
  code (on in the variant compared on the validation set).
- Selection and early stopping on the pooled balanced accuracy of the validation set: the best model is
  updated only on a strict improvement, and a phase stops after more than 10 epochs without improvement.
  The returned model is the best epoch of the last phase.
"""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .loop import _rng_state, _set_rng_state, make_scaler, validate
from .stable_adamw import StableAdamW


def exponential_warmup(total_steps: int):
    def f(step):
        return (10 ** (step / total_steps) - 1) / 9 if step < total_steps else 1.0
    return f


def phases_for(mode: str) -> list[str]:
    return {"lp": ["lp"], "ft": ["ft"], "lp+ft": ["lp", "ft"], "lora": ["lp", "lora"]}[mode]


def train_reve_official(model: nn.Module, hp: dict, train_bank, val_bank, n_classes: int, device, seed: int,
                        ckpt_path: Path | None = None, guard=None, trial=None, log=print,
                        ckpt_every_min: float = 10.0) -> dict:
    device = torch.device(device)
    model.to(device)
    use_amp = device.type == "cuda"
    bs = int(hp["batch_size"])
    micro = int(hp.get("micro_batch") or bs)
    steps = math.ceil(train_bank.n / bs)
    crit = nn.CrossEntropyLoss()
    select = hp.get("select_metric", "ba_pooled")
    plateau_metric = hp.get("plateau_metric", "acc_pooled")
    random.seed(seed)                                # mixup lambda (random.random() in dt.py)
    rng = np.random.default_rng(seed)                # order of the batches
    phases = phases_for(hp.get("training_mode", "lp+ft"))
    state = {"phase": phases[0], "epoch": 0, "global_epoch": 0, "best_val": 0.0, "best_epoch": -1,
             "best_state": None, "patience": 0, "history": [], "phase_minutes": {p: 0.0 for p in phases},
             "phase_best": {}}
    resume = None
    if ckpt_path is not None and Path(ckpt_path).exists():
        resume = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(resume["model"])
        state.update(resume["state"])
        rng = resume["np_rng"]
        random.setstate(resume["py_rng"])
        _set_rng_state(resume["rng"])
        log(f"  [resume] phase {state['phase']}, epoch {state['epoch']}")

    status = "completed"
    last_ckpt = time.time()
    for phase in phases:
        if phases.index(phase) < phases.index(state["phase"]):
            continue
        if state["phase"] != phase:                      # new phase: best score and patience restart
            state.update(phase=phase, epoch=0, best_val=0.0, patience=0, best_state=None)
        ph = "ft" if phase == "lora" else phase
        model.set_phase(phase)
        model.set_dropout(hp.get(f"dropout_{ph}", 0.0))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = StableAdamW(params, lr=hp[f"lr_{ph}"], betas=tuple(hp["betas"]), weight_decay=hp["weight_decay"],
                          eps=hp["eps"])
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=hp["plateau_factor"],
                                                             patience=hp["plateau_patience"])
        warm_ep = int(hp[f"{ph}_warmup_epochs"])
        warm = torch.optim.lr_scheduler.LambdaLR(opt, exponential_warmup(steps * warm_ep)) if warm_ep > 0 else None
        scaler = make_scaler(use_amp and bool(hp.get("grad_scaler", False)))
        if resume is not None and resume["state"]["phase"] == phase:
            opt.load_state_dict(resume["opt"])
            plateau.load_state_dict(resume["plateau"])
            if warm is not None and resume.get("warm") is not None:
                warm.load_state_dict(resume["warm"])
            scaler.load_state_dict(resume["scaler"])
            resume = None

        def save_ckpt():
            if ckpt_path is None:
                return
            tmp = Path(str(ckpt_path) + ".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "plateau": plateau.state_dict(),
                        "warm": warm.state_dict() if warm is not None else None, "scaler": scaler.state_dict(),
                        "state": state, "np_rng": rng, "py_rng": random.getstate(), "rng": _rng_state()}, tmp)
            os.replace(tmp, ckpt_path)

        n_ep = int(hp[f"{ph}_epochs"])
        while state["epoch"] < n_ep:
            t0 = time.time()
            epoch = state["epoch"]
            model.train()
            perm = rng.permutation(train_bank.n)
            losses = []
            for i in range(0, len(perm), bs):
                x, y = train_bank.get(perm[i:i + bs], device)
                opt.zero_grad(set_to_none=True)
                if hp.get("mixup", True):
                    mm = random.random()
                    pm = torch.randperm(x.shape[0], device=x.device)
                    x, y_b = mm * x + (1 - mm) * x[pm], y[pm]
                else:
                    mm, y_b = 1.0, y
                n, loss_sum = x.shape[0], 0.0
                for c in range(0, n, micro):
                    xc, ya, yb = x[c:c + micro], y[c:c + micro], y_b[c:c + micro]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out = model(xc).float()
                        lc = mm * crit(out, ya) + (1 - mm) * crit(out, yb) if mm != 1.0 else crit(out, ya)
                    lc = lc * (xc.shape[0] / n)
                    scaler.scale(lc).backward()
                    loss_sum += float(lc.detach())
                    del out, lc
                loss = torch.tensor(loss_sum)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(hp["clip_grad"]))
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
                skipped = scaler.is_enabled() and scale != scaler.get_scale()
                if warm is not None and epoch < warm_ep and not skipped:
                    warm.step()
            if not np.isfinite(np.mean(losses)):
                raise FloatingPointError(f"non-finite loss (phase {phase}, epoch {epoch})")
            v = validate(model, val_bank, device, use_amp, n_classes)
            sec = time.time() - t0
            state["phase_minutes"][phase] += sec / 60
            improved = state["best_val"] < v[select]
            if improved:
                state["best_val"], state["best_epoch"], state["patience"] = v[select], state["global_epoch"], 0
                state["best_state"] = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
                state["phase_best"][phase] = {"epoch": epoch, "val": v[select]}
            else:
                state["patience"] += 1
            state["history"].append({"phase": phase, "epoch": epoch, "global_epoch": state["global_epoch"],
                                     "loss": float(np.mean(losses)), **v, "sec": sec,
                                     "lr": opt.param_groups[0]["lr"], "patience": state["patience"]})
            log(f"  {phase} ep {epoch:3d} loss {np.mean(losses):.4f} val BA {v[select]:.4f} "
                f"acc {v[plateau_metric]:.4f} lr {opt.param_groups[0]['lr']:.2e} {'*' if improved else ''} ({sec:.0f}s)")
            if epoch > warm_ep:
                plateau.step(v[plateau_metric])
            state["epoch"] += 1
            state["global_epoch"] += 1
            if state["patience"] > int(hp["patience"]):
                log(f"  phase {phase} stopped by patience")
                break
            if guard is not None and guard.must_stop():
                save_ckpt()
                status = "interrupted"
                break
            if ckpt_path is not None and (time.time() - last_ckpt) / 60 >= ckpt_every_min:
                save_ckpt()
                last_ckpt = time.time()
        if status == "interrupted":
            break
    if state["best_state"] is None:
        state["best_state"] = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
    return {"best_state": state["best_state"], "best_epoch": state["best_epoch"], "best_score": float(state["best_val"]),
            "history": state["history"], "status": status if status == "interrupted" else "completed",
            "phase_minutes": state["phase_minutes"], "phase_best": state["phase_best"],
            "phase_epochs": {p: sum(1 for h in state["history"] if h["phase"] == p) for p in phases}}
