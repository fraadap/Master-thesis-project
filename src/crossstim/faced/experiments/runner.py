"""Execution of one job: data preparation, training or fitting, evaluation and writing of the results.

Every job writes one row per test subject and test condition to ``results/rows_<worker>.jsonl`` and one
record with the job details (selected epoch, validation history, confusion matrices) to
``results/jobs_<worker>.jsonl``. The window-level predictions are saved in ``artifacts/preds``.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import meta as FM
from .. import runtime
from ..alignment import align_subject
from ..data import FacedAdapter
from ..filters import kept_channels
from ..metrics import evaluate_predictions, subject_mean
from ..selfreport.targets import SR_TASKS, is_sr
from ..splits import Split, check_windows_in_split, heldout_sets, make_split, permute_clip_labels
from .config import TRAIN_DEFAULTS, ExpConfig
from .jobs import Job
from .registry import recipe_patch, resolve_config


@dataclass
class Context:
    adapter: FacedAdapter
    device: str = "cpu"
    worker: str = "w0"
    guard: object = None
    log: callable = print
    weights_path: Path | None = None
    caches: dict = field(default_factory=dict)


# ------------------------------------------------------------------ preparation
@dataclass
class JobData:
    cfg: ExpConfig
    split: Split
    clip_labels: np.ndarray        # label of every clip (possibly permuted), -1 = excluded; for the
                                   # self-report tasks a (subjects x clips) matrix
    n_classes: int
    channels: list[int]
    channel_names: list[str]


def prepare(job: Job, ctx: Context, cfg: ExpConfig) -> JobData:
    ad = ctx.adapter
    lab = ad.labels(job.task)
    task_clips = ad.task_clips(job.task)
    excl = set(job.overrides.get("exclude_subjects") or [])
    split = make_split(job.protocol, job.fold, task_clips, [s for s in ad.subjects() if s not in excl],
                       clip_labels=ad.meta["clip_labels"], draw=job.draw or 0, max_subjects=job.overrides.get("max_subjects"))
    if is_sr(job.task):
        from ..selfreport.ratings import load_ratings
        from ..selfreport.targets import label_matrix
        # for the self-report tasks ``perm`` permutes the individual deviations within each clip
        lab = label_matrix(job.task, load_ratings(synthetic=ad.synthetic), int(ad.meta["n_subjects_slots"]), split,
                           perm=job.perm)
    elif job.perm is not None:
        lab = permute_clip_labels(lab, job.perm, task_clips)
    kept = kept_channels(ad.channel_names(), job.drop)
    if cfg.channel_layout == "hemispheric":
        from ..models.tsception import hemispheric_order
        kept = [kept[i] for i in hemispheric_order(kept)]
    idx = ad.channel_indices(kept)
    n_classes = SR_TASKS[job.task]["n_classes"] if is_sr(job.task) else int(ad.labels(job.task).max() + 1)
    return JobData(cfg, split, np.asarray(lab), n_classes, idx, kept)


def _lab_at(lab, s, c):
    """Labels of the trials: per clip (vector) or per subject and clip (matrix, self-report tasks)."""
    lab = np.asarray(lab)
    return lab[np.asarray(s), np.asarray(c)] if lab.ndim == 2 else lab[np.asarray(c)]


def load_aligned(ctx: Context, jd: JobData, subjects, clips, fit_clips, band, win_len: int,
                 rescale: float | None = None) -> np.ndarray:
    """(n_subjects * n_clips, C, T) in float16, aligned per subject on the clips ``fit_clips`` only."""
    return load_aligned_per_subject(ctx, jd, [(s, list(clips), list(fit_clips)) for s in subjects],
                                    band, win_len, rescale)


def load_aligned_per_subject(ctx: Context, jd: JobData, plan, band, win_len: int,
                             rescale: float | None = None) -> np.ndarray:
    """``plan`` = [(subject, clips, clips for the alignment)]; the clips can differ between subjects
    (size-matched protocols). Trials are concatenated in the order of the plan."""
    cfg = jd.cfg
    n = sum(len(c) for _, c, _ in plan)
    out, i = None, 0
    for s, clips, fit_clips in plan:
        x = ctx.adapter.trials([s], clips, channels=jd.channels, band=band)[0]      # (n_clip, C, T)
        if cfg.align != "none":
            fit = x[[clips.index(c) for c in fit_clips]]
            x = align_subject(x, cfg.align, win_len, fit_trials=fit)
            if rescale is not None:
                x = x * np.float32(rescale)
        if out is None:
            out = np.empty((n, *x.shape[1:]), dtype=np.float16)
        out[i:i + len(clips)] = x.astype(np.float16)
        i += len(clips)
    return out


def _train_plan(sp: Split):
    plan = [(s, sp.subject_train_clips(s), sp.subject_train_clips(s)) for s in sp.train_subjects]
    if sp.within_segment is not None:   # seen subject: the test subjects also train, aligned as at test
        plan += [(s, list(sp.all_clips), list(sp.all_clips)) for s in sp.test_subjects]
    return plan


def within_masks(sp: Split, ws, fs: float, train: bool) -> np.ndarray:
    """``split_fm_within``. Training: windows of the test subjects entirely outside their test segment
    (the windows of the other subjects all stay). Test: windows entirely inside the test segment."""
    from ..splits import WITHIN_SEGMENT_S
    L = int(round(WITHIN_SEGMENT_S * fs))
    a, b = sp.within_segment * L, (sp.within_segment + 1) * L
    st, en = ws.win_start, ws.win_start + ws.win_len
    inside = (st >= a) & (en <= b)
    outside = (en <= a) | (st >= b)
    is_test_subj = np.isin(ws.subject, sp.test_subjects)
    return ~is_test_subj | outside if train else inside


def _plan_meta(plan, clip_labels):
    s = np.concatenate([np.full(len(c), sub) for sub, c, _ in plan])
    c = np.concatenate([np.asarray(c) for _, c, _ in plan])
    return s, c, _lab_at(clip_labels, s, c)


def _test_clips(sp: Split, conds: dict) -> list[int]:
    """Clips loaded for the test subjects. For the size-matched protocols the whole session is loaded, as
    in leave-clip-out, so the alignment of the test subjects and the T_k examples are identical."""
    ev = sorted({c for cl in conds.values() for c in cl})
    return sorted(set(ev) | set(sp.all_clips)) if sp.is_sizematched else ev


def tk_conditions(sp: Split) -> dict:
    """Extra evaluation of the shared-clip protocols on each set T_k, the BA_full term of the size-matched
    decomposition."""
    if sp.is_lco or sp.is_sizematched or sp.protocol not in ("split_fm", "lnso10"):
        return {}
    return {f"tk{k}": [c for c in v if c in sp.train_clips]
            for k, v in heldout_sets(task_clips=sp.all_clips or sp.train_clips).items()}


def _trial_meta(subjects, clips, clip_labels):
    s = np.repeat(np.asarray(subjects), len(clips))
    c = np.tile(np.asarray(clips), len(subjects))
    return s, c, _lab_at(clip_labels, s, c)


def raw_scale(ctx: Context, jd: JobData, subjects, clips, band) -> float:
    """Scale that brings the aligned data (Euclidean alignment or z-score) back to the units expected by
    the foundation models: the median, over up to 20 evenly spaced training subjects, of the median standard
    deviation of their channels. The medians keep the factor robust to the large artifacts of a few subjects."""
    sub = list(subjects)[::max(1, len(subjects) // 20)]
    vals = []
    for s in sub:
        x = ctx.adapter.trials([s], clips, channels=jd.channels, band=band)[0].astype(np.float64)
        vals.append(np.median(x.std(axis=(0, 2))))
    return float(np.median(vals))


# ------------------------------------------------------------------ result rows
def result_rows(job: Job, config_name: str, ev: dict, cond: str, variant: str, extra: dict) -> list[dict]:
    rows = []
    for s, m in ev["per_subject"].items():
        rows.append({"config": config_name, "protocol": job.protocol, "fold": job.fold, "seed": job.seed,
                     "variant": variant, "test_condition": cond, "task": job.task, "subject": s,
                     **{k: (None if isinstance(v, float) and np.isnan(v) else round(v, 5) if isinstance(v, float) else v)
                        for k, v in m.items()}, **extra, "t": round(time.time())})
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with open(path, "a") as fh:      # truncated last line: start the new record on a new line
            fh.write("\n")
    with open(path, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def env_extra(ctx: Context, minutes: float) -> dict:
    gpus = runtime.gpu_info()
    return {"gpu": gpus[0]["name"] if gpus else "cpu", "minutes": round(minutes, 2),
            "version": runtime.code_version()}


def _write(job, ctx, rows, record):
    st = runtime.state_dir()
    append_jsonl(st / "results" / f"rows_{ctx.worker}.jsonl", rows)
    append_jsonl(st / "results" / f"jobs_{ctx.worker}.jsonl", [{**record, "t": round(time.time())}])


def _conditions(jd: JobData):
    return jd.split.eval_conditions()


def _join(a, b):
    return b if a == "base" else f"{a}_{b}"


# ------------------------------------------------------------------ dispatcher
def run_job(job: Job, ctx: Context) -> str:
    if job.kind == "hpo":
        from .hpo import run_hpo_job
        return run_hpo_job(job, ctx)
    if job.kind == "select":
        return select_reve_recipe(job, ctx)
    cfg, hp_source = resolve_config(job.config)
    cfg, hp_source = recipe_patch(cfg, hp_source)
    if cfg.family == "const":
        return run_const(job, ctx, cfg)
    if cfg.family == "features":
        return run_features(job, ctx, cfg)
    return run_neural(job, ctx, cfg, hp_source)


def select_reve_recipe(job: Job, ctx: Context) -> str:
    """Choice among the variants of the REVE recipe on the validation balanced accuracy, averaged over the
    seeds; a variant replaces the default only if it is better by at least the margin."""
    from .registry import RECIPE_KEYS, RECIPE_STUDY, get_config
    from .results import load_jobs
    by_id = {j["job_id"]: j for j in load_jobs()}
    default, margin = job.overrides["default"], float(job.overrides["margin"])
    scores = {}
    for c, ids in job.overrides["candidate_jobs"].items():
        miss = [i for i in ids if i not in by_id or "val_best" not in by_id[i]]
        if miss:
            raise RuntimeError(f"recipe selection: jobs {miss} are missing")
        v = {i.split("__")[3]: float(by_id[i]["val_best"]) for i in ids}
        scores[c] = {"mean_val": float(np.mean(list(v.values()))), "per_seed": v}
    others = [c for c in scores if c != default]
    best = max(others, key=lambda c: scores[c]["mean_val"]) if others else default
    win = best if scores[best]["mean_val"] >= scores[default]["mean_val"] + margin else default
    base_hp, win_hp = get_config(default).hparams, get_config(win).hparams
    patch = {k: win_hp[k] for k in RECIPE_KEYS if win_hp.get(k) != base_hp.get(k)}
    out = {"study": RECIPE_STUDY, "winner": win, "patch": patch, "t": time.time(), "scores": scores,
           "rule": f"mean validation balanced accuracy over the seeds; a variant replaces {default} only if it "
                   f"exceeds it by at least {margin}"}
    runtime.write_json(runtime.state_dir() / "hpo_best" / f"{RECIPE_STUDY}.json", out)
    ctx.log("  REVE recipe: " + ", ".join(f"{c} {s['mean_val']:.4f}" for c, s in scores.items()) + f" -> {win} {patch}")
    return "completed"


# ------------------------------------------------------------------ majority class
def run_const(job: Job, ctx: Context, cfg: ExpConfig) -> str:
    t0 = time.time()
    jd = prepare(job, ctx, cfg)
    sp = jd.split
    n_win = int(30 // cfg.window_s)
    assert not is_sr(job.task), "the constant predictor is not used on the self-report tasks"
    train_lab = np.repeat(jd.clip_labels[sp.train_clips], n_win * len(sp.train_subjects))
    maj = int(np.bincount(train_lab, minlength=jd.n_classes).argmax())
    rows, rec = [], {"job_id": job.job_id, "config": cfg.name, "majority_class": maj}
    for cond, clips in _conditions(jd).items():
        s, c, l = _trial_meta(sp.test_subjects, clips, jd.clip_labels)
        s, c, l = (np.repeat(a, n_win) for a in (s, c, l))
        P = np.zeros((len(l), jd.n_classes), dtype=np.float32)
        P[:, maj] = 1
        ev = evaluate_predictions(P, s, c, l)
        rows += result_rows(job, cfg.name, ev, cond, job.variant, env_extra(ctx, (time.time() - t0) / 60))
        rec[f"pooled_{cond}"] = ev["pooled"]
    _write(job, ctx, rows, rec)
    return "completed"


# ------------------------------------------------------------------ classical features (CPU)
def _feature_cache(ctx: Context, cfg: ExpConfig, jd: JobData, band, subjects, clip_uv: float | None = None) -> dict:
    """Features of every window of every subject, cached on disk. ``clip_uv`` clips the amplitude of every
    channel at +-clip_uv microvolts before the features (artifact check)."""
    from ..features import feature_matrix
    key = f"feat_{cfg.features}_w{cfg.window_s:g}_{'bp%g-%g' % tuple(band) if band else 'full'}_{len(jd.channels)}ch_{hash(tuple(jd.channels)) % 10**6}"
    if clip_uv:
        key += f"_clip{clip_uv:g}"
    d = runtime.cache_dir() / key
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in subjects:
        f = d / f"sub{s:03d}.npy"
        if f.exists():
            out[s] = np.load(f)
            continue
        x = ctx.adapter.trials([s], None, channels=jd.channels, band=band, scale=1.0)[0]   # microvolts
        if clip_uv:
            x = np.clip(x, -clip_uv, clip_uv)
        F = feature_matrix(cfg.features, x, jd.channel_names, ctx.adapter.fs, cfg.window_s)
        F = F.reshape(x.shape[0], -1, F.shape[-1])                                          # (28, n_win, F)
        tmp = d / f"sub{s:03d}.{os.getpid()}.tmp.npy"
        np.save(tmp, F.astype(np.float32))
        os.replace(tmp, f)
        out[s] = F
    return out


def _xy(feats, subjects, clips, clip_labels, zsub_clips=None, windows=None):
    """``clips`` and ``zsub_clips``: a common list or a function subject -> list (size-matched protocols).
    ``windows``: indices of the windows of each trial to keep (seen-subject protocol), None = all."""
    X, S, Cc = [], [], []
    for s in subjects:
        F = feats[s]
        cl = clips(s) if callable(clips) else clips
        zc = zsub_clips(s) if callable(zsub_clips) else zsub_clips
        if zc is not None:  # per-subject z-score on the available clips, without labels
            ref = F[zc].reshape(-1, F.shape[-1])
            F = (F - ref.mean(0)) / (ref.std(0) + 1e-8)
        Fx = F[cl] if windows is None else F[cl][:, list(windows)]
        X.append(Fx.reshape(-1, F.shape[-1]))
        S.append(np.full(Fx.shape[0] * Fx.shape[1], s))
        Cc.append(np.repeat(cl, Fx.shape[1]))
    X, S, Cc = np.concatenate(X), np.concatenate(S), np.concatenate(Cc)
    y = _lab_at(clip_labels, S, Cc)
    keep = y >= 0                      # self-report tasks: trials without a label
    return X[keep], S[keep], Cc[keep], y[keep]


def _fit_clf(kind, C, X, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    clf = LogisticRegression(C=C, max_iter=3000) if kind == "lr" else LinearSVC(C=C, max_iter=5000, random_state=seed)
    return make_pipeline(StandardScaler(), clf).fit(X, y)


def _proba(model, X, n_classes):
    est = model[-1]
    cls = est.classes_
    if hasattr(est, "predict_proba"):
        p = model.predict_proba(X)
    else:   # linear SVM: softmax of the decision function
        z = model.decision_function(X)
        if z.ndim == 1:
            z = np.stack([-z, z], 1)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    out = np.zeros((len(X), n_classes), dtype=np.float32)
    out[:, cls] = p
    return out


def run_features(job: Job, ctx: Context, cfg: ExpConfig) -> str:
    """Linear classifier on the DE and asymmetry features. The classifier (logistic regression or linear
    SVM) and its regularization C are selected on the validation subjects. Optional overrides:
    ``zsub_fit`` (``seen``: z-score statistics of the test subjects from the seen clips only; ``neutral``:
    from the neutral clips in the training set of the fold, for every subject), ``drop_bands`` (band
    indices removed from the features), ``clip_uv``, ``exclude_subjects``."""
    t0 = time.time()
    jd = prepare(job, ctx, cfg)
    sp = jd.split
    conds = {**_conditions(jd), **tk_conditions(sp)}
    all_eval = _test_clips(sp, conds)
    subs = sp.train_subjects + sp.val_subjects + sp.test_subjects
    feats = _feature_cache(ctx, cfg, jd, job.band, subs, clip_uv=job.overrides.get("clip_uv"))
    drop_b = job.overrides.get("drop_bands")
    if drop_b:   # columns are ordered (channel or pair) x band, so the band of a column is its index mod 5
        from ..features import BANDS5
        keep_col = ~np.isin(np.arange(next(iter(feats.values())).shape[-1]) % len(BANDS5), drop_b)
        feats = {s: F[..., keep_col] for s, F in feats.items()}
    z = cfg.feature_zsub
    zfit = job.overrides.get("zsub_fit")
    if zfit == "neutral":
        zneu = [c for c, k in enumerate(FM.CLIP_LABELS) if k == FM.NEUTRAL_CLASS and c not in sp.unseen_clips]
        assert zneu, "no neutral clip in the training set of the fold"
    elif zfit not in (None, "seen"):
        raise ValueError(f"unknown zsub_fit: {zfit}")

    win = None
    if sp.within_segment is not None:      # 10 s windows = segments: window k for testing, the others for training
        n_win = next(iter(feats.values())).shape[1]
        assert n_win == 3, f"split_fm_within needs windows of 10 s (3 per trial), found {n_win}"
        win = ([w for w in range(n_win) if w != sp.within_segment], [sp.within_segment])

    zs_tr = zneu if zfit == "neutral" else sp.subject_train_clips
    zs_va = zneu if zfit == "neutral" else sp.train_clips
    zs_te = zneu if zfit == "neutral" else (sp.train_clips if zfit == "seen" else all_eval)

    def data(lab):
        tr = _xy(feats, sp.train_subjects, sp.subject_train_clips, lab, zs_tr if z else None)
        if win is not None:
            tw = _xy(feats, sp.test_subjects, all_eval, lab, zs_te if z else None, windows=win[0])
            tr = tuple(np.concatenate([a, b]) for a, b in zip(tr, tw))
        va = _xy(feats, sp.val_subjects, sp.train_clips, lab, zs_va if z else None)
        te = {cond: _xy(feats, sp.test_subjects, cl, lab, zs_te if z else None,
                        windows=None if win is None else win[1]) for cond, cl in conds.items()}
        return tr, va, te

    tr, va, te = data(jd.clip_labels)
    allowed = sorted(set().union(*[sp.subject_train_clips(s) for s in sp.train_subjects]))
    check_windows_in_split(tr[1], tr[2], sp.train_subjects + (sp.test_subjects if win else []), allowed, "train")
    if sp.is_sizematched:
        _check_train_size(sp, len(tr[1]) // max(1, sp.n_train_trials()), len(tr[1]), job)
    best = (-1, None, None)
    grid = []
    for kind in cfg.hp("clf", ["lr"]):
        for C in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
            m = _fit_clf(kind, C, tr[0], tr[3], job.seed)
            ev = evaluate_predictions(_proba(m, va[0], jd.n_classes), va[1], va[2], va[3])
            score = subject_mean(ev["per_subject"])
            grid.append({"clf": kind, "C": C, "val_ba": round(score, 4)})
            if score > best[0]:
                best = (score, kind, C)
    _, kind, C = best
    model = _fit_clf(kind, C, tr[0], tr[3], job.seed)
    rows, rec = [], {"job_id": job.job_id, "config": cfg.name, "clf": kind, "C": C, "val_ba": best[0], "grid": grid,
                     **_size_info(sp)}
    extra = {**env_extra(ctx, 0), **_draw_extra(sp)}
    preds = {}
    for cond, (X, S, Cc, y) in te.items():
        P = _proba(model, X, jd.n_classes)
        ev = evaluate_predictions(P, S, Cc, y)
        rows += result_rows(job, cfg.name, ev, cond, job.variant, extra)
        rec[f"pooled_{cond}"] = ev["pooled"]
        rec[f"confusion_{cond}"] = ev["confusion_win"]
        preds[cond] = (P, S, Cc, y)
    if job.perm is None and not is_sr(job.task):   # window-level predictions (clip x window heatmaps)
        keep = [c for c in _conditions(jd) if c in preds]
        if keep:
            pdir = runtime.state_dir() / "artifacts" / "preds"
            pdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pdir / f"{job.job_id}.npz",
                                probs=np.concatenate([preds[c][0] for c in keep]).astype(np.float16),
                                subject=np.concatenate([preds[c][1] for c in keep]),
                                clip=np.concatenate([preds[c][2] for c in keep]),
                                label=np.concatenate([preds[c][3] for c in keep]))
    # permuted labels: refits with the same classifier and C
    sr_perm = {}
    if job.n_perm and job.perm is None:
        task_clips = ctx.adapter.task_clips(job.task)
        null = {cond: [] for cond in conds}
        for k in range(job.n_perm):
            if is_sr(job.task):
                from ..selfreport.ratings import load_ratings
                from ..selfreport.targets import label_matrix
                lab_k = label_matrix(job.task, load_ratings(synthetic=ctx.adapter.synthetic), jd.clip_labels.shape[0],
                                     sp, perm=k)
            else:
                lab_k = permute_clip_labels(jd.clip_labels, k, task_clips)
            trk, _, tek = data(lab_k)
            mk = _fit_clf(kind, C, trk[0], trk[3], job.seed)
            for cond, (X, S, Cc, y) in tek.items():
                Pk = _proba(mk, X, jd.n_classes)
                if is_sr(job.task):
                    sr_perm.setdefault(cond, []).append((Pk, S, Cc))
                ev = evaluate_predictions(Pk, S, Cc, y)
                null[cond].append(subject_mean(ev["per_subject"]))
                if sp.is_lco or sp.is_sizematched:  # needed per subject for memorization and the corrections
                    rows += result_rows(job, cfg.name, ev, cond, _join(job.variant, f"perm{k}"), extra)
        for cond in conds:
            obs = subject_mean(evaluate_predictions(*preds[cond])["per_subject"])
            nl = np.asarray(null[cond])
            rec[f"perm_{cond}"] = {"observed": obs, "null_mean": float(nl.mean()),
                                   "null_p95": float(np.percentile(nl, 95)),
                                   "p": float((1 + np.sum(nl >= obs)) / (1 + len(nl))), "n_perm": len(nl)}
    if is_sr(job.task):
        save_sr_preds(job, jd, {c: v[:3] for c, v in preds.items() if c in conds and not c.startswith("tk")},
                      perms=sr_perm or None)
    minutes = (time.time() - t0) / 60
    for r in rows:
        r["minutes"] = round(minutes, 2)
    rec["minutes"] = minutes
    _write(job, ctx, rows, rec)
    return "completed"


def _trial_level(P, S, C, n_classes):
    """Trial-level predictions: mean over the windows of the log-odds of the high class (binary tasks) and
    of the probabilities. Returns (subjects, clips, p, probs)."""
    key = S.astype(np.int64) * 1000 + C.astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    P = np.asarray(P, dtype=np.float64)
    probs = np.zeros((len(uk), P.shape[1]))
    np.add.at(probs, inv, P)
    cnt = np.bincount(inv, minlength=len(uk))[:, None]
    probs /= cnt
    if n_classes == 2:
        lo = np.log(P[:, 1] + 1e-6) - np.log(P[:, 0] + 1e-6)
        p = np.bincount(inv, weights=lo, minlength=len(uk)) / cnt[:, 0]
    else:
        p = np.full(len(uk), np.nan)
    return uk // 1000, uk % 1000, p, probs


def save_sr_preds(job: Job, jd: JobData, conds: dict, perms: dict | None = None) -> None:
    """Trial-level predictions of the self-report tasks in ``artifacts/srpreds/<job>.npz``. ``conds``: condition
    -> (window probabilities, subjects, clips); ``perms``: condition -> [(P, S, C)] of the models refitted with
    the individual deviations permuted within each clip (classical features only)."""
    out = {"subject": [], "clip": [], "cond": [], "p": [], "probs": [], "perm_p": []}
    for cond, (P, S, Cc) in conds.items():
        s, c, p, pr = _trial_level(P, S, Cc, jd.n_classes)
        out["subject"].append(s)
        out["clip"].append(c)
        out["p"].append(p)
        out["probs"].append(pr)
        out["cond"].append(np.full(len(s), cond))
        if perms and cond in perms:
            pp = []
            for Pk, Sk, Ck in perms[cond]:
                sk, ck, pk, _ = _trial_level(Pk, Sk, Ck, jd.n_classes)
                m = dict(zip(zip(sk.tolist(), ck.tolist()), pk))
                pp.append([m.get((a, b), np.nan) for a, b in zip(s.tolist(), c.tolist())])
            out["perm_p"].append(np.asarray(pp).T)          # (trial, n_perm)
    d = runtime.state_dir() / "artifacts" / "srpreds"
    d.mkdir(parents=True, exist_ok=True)
    arr = {k: np.concatenate(v) for k, v in out.items() if v and k != "perm_p"}
    if out["perm_p"]:
        arr["perm_p"] = np.concatenate(out["perm_p"]).astype(np.float32)
    np.savez_compressed(d / f"{job.job_id}.npz", **arr, protocol=job.protocol, fold=job.fold, seed=job.seed,
                        task=job.task, variant=job.variant, perm=-1 if job.perm is None else job.perm)


def _check_train_size(sp: Split, windows_per_trial: int, n_windows: int, job: Job) -> None:
    """Same number of training windows as the corresponding leave-clip-out fold."""
    lco = make_split(sp.protocol.replace("_sizematched", "_lco"), sp.fold, sp.all_clips, None,
                     max_subjects=job.overrides.get("max_subjects"))
    lco_trials = sum(len(lco.subject_train_clips(s)) for s in lco.train_subjects if s in sp.train_subjects)
    assert n_windows == lco_trials * windows_per_trial, \
        f"training windows {n_windows} != leave-clip-out {lco_trials * windows_per_trial}"


def _size_info(sp: Split) -> dict:
    if not sp.is_sizematched:
        return {}
    from ..splits import coverage
    cov = coverage(sp)
    return {"draw": sp.draw, "heldout_clips": sp.heldout_clips, "coverage": cov,
            "coverage_frac_mean": float(np.mean(list(cov.values()))) / max(1, len(sp.train_subjects))}


def _draw_extra(sp: Split) -> dict:
    return {"draw": sp.draw} if sp.is_sizematched else {}


# ------------------------------------------------------------------ neural decoders
def build_banks(job: Job, ctx: Context, jd: JobData, win_len: int, need_train=True, need_test=True):
    from ..training.loop import TrialBank
    cfg, sp = jd.cfg, jd.split
    conds = _conditions(jd)
    all_eval = _test_clips(sp, conds)
    plan = _train_plan(sp)
    rescale = raw_scale(ctx, jd, sp.train_subjects, sp.train_clips, job.band) if cfg.align_rescale else None
    # ``ea_fit=seen``: alignment of the test subjects estimated on the training clips of the fold only
    ea_fit_test = sp.train_clips if job.overrides.get("ea_fit") == "seen" else all_eval
    key = (job.protocol, job.fold, job.task, tuple(job.band or ()), job.drop, cfg.align,
           job.overrides.get("ea_fit"),
           win_len, rescale is not None, tuple(jd.channels), tuple(sp.train_subjects), need_test, sp.draw)
    if key in ctx.caches:
        arrs = ctx.caches[key]
    else:
        while len(ctx.caches) >= int(os.environ.get("FACED_CACHE_ENTRIES", 3)):
            ctx.caches.pop(next(iter(ctx.caches)))
        arrs = {
            "train": load_aligned_per_subject(ctx, jd, plan, job.band, win_len, rescale) if need_train else None,
            "val": load_aligned(ctx, jd, sp.val_subjects, sp.train_clips, sp.train_clips, job.band, win_len, rescale),
            "test": load_aligned(ctx, jd, sp.test_subjects, all_eval, ea_fit_test, job.band, win_len, rescale)
            if need_test else None,
        }
        ctx.caches[key] = arrs
    dev = ctx.device
    banks = {}
    if need_train:
        s, c, l = _plan_meta(plan, jd.clip_labels)
        banks["train"] = TrialBank(arrs["train"], s, c, l, win_len, jd.cfg.overlap_train, dev)
        if is_sr(job.task):
            banks["train"].keep(banks["train"].ws.label >= 0)
        if sp.within_segment is not None:
            banks["train"].keep(within_masks(sp, banks["train"].ws, ctx.adapter.fs, train=True))
            _check_within(sp, banks["train"].ws, ctx.adapter.fs)
        ws = banks["train"].ws
        for sub in sp.train_subjects:   # no window outside the training clips of its subject
            m = ws.subject == sub
            check_windows_in_split(ws.subject[m], ws.clip[m], [sub], sp.subject_train_clips(sub), "train")
        if sp.is_sizematched and not is_sr(job.task):
            per_trial = len(ws.win_trial) // max(1, len(ws.trial_subject))
            _check_train_size(sp, per_trial, banks["train"].n, job)
    s, c, l = _trial_meta(sp.val_subjects, sp.train_clips, jd.clip_labels)
    banks["val"] = TrialBank(arrs["val"], s, c, l, win_len, 0.0, dev)
    if is_sr(job.task):
        banks["val"].keep(banks["val"].ws.label >= 0)
    check_windows_in_split(banks["val"].ws.subject, banks["val"].ws.clip, sp.val_subjects, sp.train_clips, "val")
    if need_test:
        s, c, l = _trial_meta(sp.test_subjects, all_eval, jd.clip_labels)
        banks["test"] = TrialBank(arrs["test"], s, c, l, win_len, 0.0, dev)
        if is_sr(job.task):
            banks["test"].keep(banks["test"].ws.label >= 0)
        if sp.within_segment is not None:
            banks["test"].keep(within_masks(sp, banks["test"].ws, ctx.adapter.fs, train=False))
            assert banks["test"].n > 0, "split_fm_within: no test window inside the segment"
        check_windows_in_split(banks["test"].ws.subject, banks["test"].ws.clip, sp.test_subjects, all_eval, "test")
    return banks


def _check_within(sp: Split, ws, fs: float) -> None:
    """No training window of a test subject touches its test segment."""
    from ..splits import WITHIN_SEGMENT_S
    L = int(round(WITHIN_SEGMENT_S * fs))
    a, b = sp.within_segment * L, (sp.within_segment + 1) * L
    m = np.isin(ws.subject, sp.test_subjects)
    overlap = (ws.win_start[m] < b) & (ws.win_start[m] + ws.win_len > a)
    assert not overlap.any(), "LEAKAGE in split_fm_within: training windows inside the test segment"


def make_model(ctx: Context, cfg: ExpConfig, n_ch: int, win_len: int, n_classes: int, channel_names=None):
    from ..models import build_model
    wp = ctx.weights_path
    if cfg.model == "cbramod" and cfg.pretrained and wp is None:
        if ctx.adapter.synthetic:
            ctx.log("  [synthetic] CBraMod weights not available: random weights")
            cfg = ExpConfig.from_dict({**cfg.to_dict(), "pretrained": False})
        else:
            raise FileNotFoundError("CBraMod weights not found (weights/cbramod_pretrained.pth in the data package).")
    return build_model(cfg, n_ch, win_len, n_classes, ctx.adapter.fs, pretrained_path=wp,
                       channel_names=channel_names, synthetic=ctx.adapter.synthetic, log=ctx.log)


def run_neural(job: Job, ctx: Context, cfg: ExpConfig, hp_source: str) -> str:
    import torch

    from ..models.lora import count_trainable
    from ..training.loop import fit, predict
    from ..training.tta import bnalpha_predict, has_bn
    t0 = time.time()
    hp = {**TRAIN_DEFAULTS, **cfg.hparams, **job.overrides.get("hparams", {})}
    torch.manual_seed(job.seed)
    np.random.seed(job.seed % 2**32)
    jd = prepare(job, ctx, cfg)
    sp = jd.split
    win_len = int(round(cfg.window_s * ctx.adapter.fs))
    banks = build_banks(job, ctx, jd, win_len)
    model = make_model(ctx, cfg, len(jd.channels), win_len, jd.n_classes, jd.channel_names)
    params = count_trainable(model)
    ctx.log(f"  {job.job_id}: train {banks['train'].n} windows, val {banks['val'].n}, test {banks['test'].n}; "
            f"trainable parameters {params['trainable']:,}/{params['total']:,}; hyperparameters from {hp_source}")
    st = runtime.state_dir()
    ckpt = st / "ckpt" / f"{job.job_id}.pt"
    res = fit(model, hp, cfg.recipe, banks["train"], banks["val"], jd.n_classes, ctx.device,
              job.seed, ckpt_path=ckpt, guard=ctx.guard, log=ctx.log)
    if res["status"] == "interrupted":
        return "interrupted"
    model.load_state_dict(res["best_state"])
    test = banks["test"]
    P = predict(model, test, ctx.device, amp=hp.get("amp", True))
    minutes = (time.time() - t0) / 60
    extra = {**env_extra(ctx, minutes), "hp_source": hp_source, "best_epoch": res["best_epoch"]}
    rows = []
    rec = {"job_id": job.job_id, "config": cfg.name, "status": res["status"], "best_epoch": res["best_epoch"],
           "val_best": res["best_score"], "history": res["history"], "params": params, "hp": hp,
           "hp_source": hp_source, "cfg": cfg.to_dict(), "minutes": minutes,
           "pretrained": getattr(model, "pretrained_info", None),
           "phase_minutes": res.get("phase_minutes"), "phase_epochs": res.get("phase_epochs"),
           "phase_best": res.get("phase_best")}
    conds = _conditions(jd)
    rec.update(_size_info(sp))
    extra.update(_draw_extra(sp))
    for cond, clips in {**conds, **tk_conditions(sp)}.items():
        m = np.isin(test.ws.clip, clips)
        ev = evaluate_predictions(P[m], test.ws.subject[m], test.ws.clip[m], test.ws.label[m])
        rows += result_rows(job, cfg.name, ev, cond, job.variant, extra)
        rec[f"pooled_{cond}"] = ev["pooled"]
        rec[f"confusion_{cond}"] = ev["confusion_win"]
    pdir = st / "artifacts" / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pdir / f"{job.job_id}.npz", probs=P.astype(np.float16), subject=test.ws.subject,
                        clip=test.ws.clip, label=test.ws.label)
    if is_sr(job.task):
        save_sr_preds(job, jd, {cond: (P[np.isin(test.ws.clip, cl)], test.ws.subject[np.isin(test.ws.clip, cl)],
                                       test.ws.clip[np.isin(test.ws.clip, cl)]) for cond, cl in conds.items()})

    # per-subject batch normalization statistics, n0 chosen on the validation subjects
    if cfg.tta_bnalpha and has_bn(model) and job.perm is None and not sp.is_sizematched:
        val_out = bnalpha_predict(model, banks["val"], ctx.device, n0_list=(8, 32, 128))
        vs = {k: subject_mean(evaluate_predictions(v, banks["val"].ws.subject, banks["val"].ws.clip,
                                                   banks["val"].ws.label)["per_subject"]) for k, v in val_out.items()}
        n0_sel = int(max(vs, key=vs.get).split("n0")[-1])
        rec["bnalpha_val"] = vs
        rec["bnalpha_n0_selected"] = n0_sel
        tout = bnalpha_predict(model, test, ctx.device, n0_list=(0, 8, 32, 128))
        for tv, Pt in tout.items():
            for cond, clips in conds.items():
                m = np.isin(test.ws.clip, clips)
                ev = evaluate_predictions(Pt[m], test.ws.subject[m], test.ws.clip[m], test.ws.label[m])
                rows += result_rows(job, f"{cfg.name}_bnalpha", ev, cond, _join(job.variant, tv), extra)
                if tv.endswith(f"_n0{n0_sel}"):  # copy under a stable name for the n0 chosen on validation
                    rows += result_rows(job, f"{cfg.name}_bnalpha", ev, cond,
                                        _join(job.variant, tv.replace(f"_n0{n0_sel}", "_n0sel")), extra)
    rec["minutes"] = (time.time() - t0) / 60
    _write(job, ctx, rows, rec)
    if ckpt.exists():
        ckpt.unlink()
    return res["status"]
