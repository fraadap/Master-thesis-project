"""Table of the FACED self-report ratings, one row per subject and clip.

Source: ``After_remarks.mat`` (or ``.pkl``) in the folder of each subject (``sub000`` ... ``sub122``) of the
behavioral release. The variable holds ``score`` (28 x 12 ratings, 0-7), ``trial`` (order of presentation)
and ``vid`` (index of the clip, 1-28). The order of the twelve columns of ``score``, confirmed by
``DataStructureOfBehaviouralData.xlsx``, is

    joy, tenderness, inspiration, amusement, anger, disgust, fear, sadness, arousal, valence, familiarity, liking

on a 0-7 scale (valence: 0 very negative, 7 very positive; the other items: 0 not at all, 7 very much).

The rows of ``score`` follow the order of presentation and ``vid[k]`` is the clip of row k. The structure file
does not state this, so the table is built with this alignment only if the data agree with it: the most rated
discrete emotion must match the category of the clip more often than with the canonical order. Further
blocking checks: every discrete item must peak on its own category in at least four of eight cases, valence
must be higher on positive than on negative clips, and the mean agreement must stay above 0.2 (chance 1/8).

Derived columns, computed within each subject over the 28 clips: z-score, median split (ties broken by a small
seeded perturbation), split without the trials tied at the median, most rated discrete emotion. The hash of
the canonical content of the table (a fixed-format CSV, independent of the parquet library) is checked
against the one recorded when the table was first built.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import meta as FM
from .. import runtime

ITEMS = ["joy", "tenderness", "inspiration", "amusement", "anger", "disgust", "fear", "sadness",
         "arousal", "valence", "familiarity", "liking"]
DISCRETE = ITEMS[:8]
# discrete item -> FACED category (0 anger ... 8 tenderness; 4 = neutral has no item)
ITEM_CATEGORY = {"joy": 7, "tenderness": 8, "inspiration": 6, "amusement": 5,
                 "anger": 0, "disgust": 1, "fear": 2, "sadness": 3}
DERIVED_ITEMS = ["valence", "arousal", "liking", "familiarity"]
SEED_TIES = 20261127
SEED_ARGMAX = 20261128
MIN_CONCORDANCE = 0.2
MIN_COLUMN_MATCHES = 4
EXPECTED_RATINGS_SHA: str | None = "8a310d48e962bdf874911c596b65391c58dd099f0741b65fa6e62273677d6cf9"


class RatingsError(RuntimeError):
    """A blocking check on the ratings failed."""


# ------------------------------------------------------------------ reading the files
def _simplify(obj):
    """MATLAB structs, numpy records and nested objects -> dict, list, np.ndarray."""
    if isinstance(obj, dict):
        return {k: _simplify(v) for k, v in obj.items() if not str(k).startswith("__")}
    if hasattr(obj, "_fieldnames"):                                   # scipy mat_struct
        return {f: _simplify(getattr(obj, f)) for f in obj._fieldnames}
    if isinstance(obj, np.ndarray) and obj.dtype.names:               # structured array
        if obj.size == 1:
            return {n: _simplify(obj[n].item() if obj[n].size == 1 else obj[n]) for n in obj.dtype.names}
        return [{n: _simplify(r[n]) for n in obj.dtype.names} for r in obj.ravel()]
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        return [_simplify(x) for x in obj.ravel()]
    if isinstance(obj, (list, tuple)):
        return [_simplify(x) for x in obj]
    if isinstance(obj, pd.DataFrame):
        return {c: obj[c].to_numpy() for c in obj.columns}
    return obj


def _read_h5(path):
    import h5py

    def conv(f, node):
        if isinstance(node, h5py.Group):
            return {k: conv(f, node[k]) for k in node.keys() if not k.startswith("#")}
        arr = node[()]
        if arr.dtype == h5py.ref_dtype:
            return [conv(f, f[r]) for r in arr.ravel()]
        return np.asarray(arr).T          # MATLAB stores in column order
    with h5py.File(path, "r") as f:
        return {k: conv(f, f[k]) for k in f.keys() if not k.startswith("#")}


def read_any(path) -> dict:
    path = Path(path)
    if path.suffix == ".pkl":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        return _simplify(obj) if isinstance(obj, dict) else {"After_remarks": _simplify(obj)}
    try:
        from scipy.io import loadmat
        return _simplify(loadmat(path, squeeze_me=True, struct_as_record=False))
    except NotImplementedError:                                       # MATLAB v7.3 = HDF5
        return _simplify(_read_h5(path))


def _ci_get(d: dict, name: str):
    for k, v in d.items():
        if str(k).lower() == name.lower():
            return v
    return None


def parse_after_remarks(raw: dict) -> dict:
    """Normalize the content of After_remarks to score (28, 12), trial (28,), vid (28,) and extra fields."""
    rem = _ci_get(raw, "After_remarks")
    if rem is None:                       # in the released .mat files the variable is After_remark
        rem = _ci_get(raw, "After_remark")
    if rem is None:
        keys = [k for k in raw if not str(k).startswith("__")]
        rem = raw[keys[0]] if len(keys) == 1 and not isinstance(raw[keys[0]], np.ndarray) else raw
    if isinstance(rem, list) and rem and isinstance(rem[0], dict):           # struct array 1 x 28
        fields = {k for r in rem for k in r}
        rem = {f: [r.get(f) for r in rem] for f in fields}
    if not isinstance(rem, dict):
        raise RatingsError(f"After_remarks with unexpected structure: {type(rem)}")
    score, trial, vid = _ci_get(rem, "score"), _ci_get(rem, "trial"), _ci_get(rem, "vid")
    if score is None or trial is None or vid is None:
        raise RatingsError(f"After_remarks without score/trial/vid: fields {sorted(map(str, rem))}")
    score = np.asarray([np.ravel(np.asarray(s, dtype=float)) for s in score]) if isinstance(score, list) \
        else np.asarray(score, dtype=float)
    if score.shape == (12, 28):
        score = score.T
    if score.shape != (28, 12):
        raise RatingsError(f"score has shape {score.shape}, expected 28 x 12")
    trial = np.ravel(np.asarray(trial, dtype=float))
    vid = np.ravel(np.asarray(vid, dtype=float))
    if trial.shape != (28,) or vid.shape != (28,):
        raise RatingsError(f"trial {trial.shape} / vid {vid.shape}: 28 values expected")
    extra = {}
    for k, v in rem.items():         # arithmetic task between the blocks (kept apart, not used)
        if str(k).lower() in ("accuracy", "responsetime"):
            try:
                extra[k] = np.ravel(np.asarray(v, dtype=float))
            except (TypeError, ValueError):          # irregular nesting, flattened by hand
                extra[k] = np.asarray([float(x) for x in np.ravel(np.asarray(v, dtype=object))
                                       for x in np.ravel(np.asarray(x, dtype=float))])
    return {"score": score, "trial": trial.astype(int), "vid": vid.astype(int), "extra": extra,
            "fields": {str(k): _describe(v) for k, v in rem.items()}}


def _describe(v) -> str:
    try:
        return f"{np.shape(v)} {type(v).__name__}"
    except ValueError:
        return f"list of {len(v)} irregular elements ({type(v).__name__})"


def find_subject_files(roots=None) -> dict[int, Path]:
    """sub000 ... sub122 -> After_remarks file (the .mat file wins over the .pkl file)."""
    hits = {}
    for name in ("After_remarks.pkl", "After_remarks.mat"):
        for p in runtime.find_all(name, roots=roots, max_depth=9):
            m = re.search(r"sub(\d{3})", str(p.parent), re.I)
            if m:
                hits[int(m.group(1))] = p
    return dict(sorted(hits.items()))


# ------------------------------------------------------------------ alignment and checks
def _argmax8(score_rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Category of the most rated discrete item; ties between items broken at random (seeded)."""
    d = score_rows[:, :8] + rng.uniform(0, 1e-6, size=(len(score_rows), 8))
    return np.array([ITEM_CATEGORY[DISCRETE[k]] for k in d.argmax(1)])


def concordance(score: np.ndarray, clips: np.ndarray, seed: int = SEED_ARGMAX) -> float:
    """Share of the non-neutral trials in which the most rated discrete emotion is the category of the clip."""
    cat = np.asarray(FM.CLIP_LABELS)[clips]
    am = _argmax8(score, np.random.default_rng(seed))
    nn = cat != FM.NEUTRAL_CLASS
    return float((am[nn] == cat[nn]).mean())


def choose_alignment(parsed: dict[int, dict]) -> dict:
    """Row k of score <-> clip vid[k] - 1. The check stops if the canonical order (row k <-> clip k)
    explains the ratings at least as well."""
    conc = {"vid": [], "canonical": []}
    identical = True
    for s, p in parsed.items():
        vid = p["vid"] - 1
        if sorted(vid.tolist()) != list(range(28)):
            raise RatingsError(f"sub{s:03d}: vid is not a permutation of 1-28 ({p['vid'].tolist()})")
        identical &= bool((vid == np.arange(28)).all())
        conc["vid"].append(concordance(p["score"], vid))
        conc["canonical"].append(concordance(p["score"], np.arange(28)))
    mv, mc = float(np.mean(conc["vid"])), float(np.mean(conc["canonical"]))
    if not identical and mc >= mv:
        raise RatingsError(f"alignment by vid contradicted by the data: agreement {mv:.3f} with vid, "
                           f"{mc:.3f} with the canonical order")
    return {"concordance_vid": mv, "concordance_canonical": mc, "vid_identity_everywhere": identical,
            "alignment": "vid"}


def canonical_rows(p: dict, alignment: str) -> tuple[np.ndarray, np.ndarray]:
    """score (28, 12) and position of presentation (28,), indexed by canonical clip 0-27."""
    clips = p["vid"] - 1 if alignment == "vid" else np.arange(28)
    order = np.argsort(clips)
    return p["score"][order], p["trial"][order]


def check_stimuli_info(roots=None) -> dict:
    """``Stimuli_info.xlsx``: the category of every vid must match the clip-to-category map of the code."""
    paths = runtime.find_all("Stimuli_info.xlsx", roots=roots, max_depth=9)
    if not paths:
        return {"status": "file not found: the check rests on the agreement of the ratings"}
    df = pd.read_excel(paths[0])
    cats = {c.lower(): i for i, c in enumerate(FM.CATEGORIES)}
    emo_col = next((c for c in df.columns if df[c].astype(str).str.strip().str.lower().isin(cats).sum() >= 20), None)
    vid_col = next((c for c in df.columns if pd.to_numeric(df[c], errors="coerce").dropna().astype(int)
                    .isin(range(1, 29)).sum() >= 28 and re.search(r"vid|video|clip|no|index|id", str(c), re.I)), None)
    if emo_col is None or vid_col is None:
        raise RatingsError(f"Stimuli_info.xlsx: columns not recognized {list(df.columns)}\n{df.head(10)}")
    bad = []
    for _, r in df.iterrows():
        v = pd.to_numeric(r[vid_col], errors="coerce")
        e = str(r[emo_col]).strip().lower()
        if pd.isna(v) or e not in cats or not 1 <= int(v) <= 28:
            continue
        if FM.CLIP_LABELS[int(v) - 1] != cats[e]:
            bad.append((int(v), e, FM.CATEGORIES[FM.CLIP_LABELS[int(v) - 1]]))
    if bad:
        raise RatingsError(f"Stimuli_info.xlsx does not match the clip-to-category map: {bad}")
    return {"status": "matches", "file": str(paths[0]), "columns": [str(vid_col), str(emo_col)]}


def column_check(df: pd.DataFrame) -> dict:
    """Mean of every item by category: every discrete item should peak on its own category, and valence
    should be higher on positive than on negative clips."""
    tab = df.groupby("category")[ITEMS].mean().reindex(FM.CATEGORIES)
    matches = {it: FM.CATEGORIES[int(np.argmax(tab[it].to_numpy()))] == FM.CATEGORIES[ITEM_CATEGORY[it]]
               for it in DISCRETE}
    val = df.assign(v=np.asarray(FM.CLIP_VALENCE)[df["clip"].to_numpy(int)]).groupby("v")["valence"].mean()
    out = {"table": tab.round(2).to_dict(), "item_max_on_own_category": matches,
           "n_matches": int(sum(matches.values())), "valence_pos_minus_neg": float(val.get(1) - val.get(-1))}
    if out["n_matches"] < MIN_COLUMN_MATCHES or out["valence_pos_minus_neg"] <= 0:
        raise RatingsError("order of the columns of score not confirmed: item means by category\n"
                           + tab.round(2).to_string() + f"\nvalence positive - negative {out['valence_pos_minus_neg']:.2f}")
    return out


# ------------------------------------------------------------------ derived columns
def add_derived(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """z, bin and bin_strict for valence, arousal, liking and familiarity (within subject, 28 clips); argmax8;
    agreement of argmax8 with the category of the clip."""
    df = df.sort_values(["subject", "clip"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED_TIES)
    info = {"constant": {}, "ties_at_median": {}, "seed_ties": SEED_TIES}
    for it in DERIVED_ITEMS:
        z, b, bs = (np.full(len(df), np.nan) for _ in range(3))
        consts, ties = [], {}
        for s, idx in df.groupby("subject").indices.items():
            v = df[it].to_numpy(float)[idx]
            if np.nanstd(v) == 0 or np.isnan(v).any():
                consts.append(int(s))
                continue
            z[idx] = (v - v.mean()) / v.std()
            med = np.median(v)
            ties[int(s)] = int((v == med).sum())
            order = np.argsort(v + rng.uniform(0, 1e-6, len(v)), kind="stable")
            bb = np.zeros(len(v))
            bb[order[len(v) // 2:]] = 1                       # 14 above, 14 below
            b[idx] = bb
            bs[idx] = np.where(v > med, 1.0, np.where(v < med, 0.0, np.nan))
        df[f"{it}_z"], df[f"{it}_bin"], df[f"{it}_bin_strict"] = z, b, bs
        info["constant"][it] = consts
        info["ties_at_median"][it] = ties
    arng = np.random.default_rng(SEED_ARGMAX)
    am = np.empty(len(df), dtype=int)
    for s, idx in df.groupby("subject").indices.items():
        am[idx] = _argmax8(df[DISCRETE].to_numpy(float)[idx], arng)
    df["argmax8"] = am
    df["concordant"] = np.where(df["category_idx"] == FM.NEUTRAL_CLASS, np.nan,
                                (am == df["category_idx"]).astype(float))
    return df, info


# ------------------------------------------------------------------ building the table
def build_table(parsed: dict[int, dict], log=print) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``parsed``: subject -> output of :func:`parse_after_remarks`. Returns (table, arithmetic task, meta)."""
    align = choose_alignment(parsed)
    log(f"[ratings] alignment of the rows: {align}")
    rows, task_rows = [], []
    for s, p in parsed.items():
        score, pos = canonical_rows(p, align["alignment"])
        for c in range(28):
            rows.append({"subject": s, "clip": c, "vid": c + 1, "trial_position": int(pos[c]),
                         "category": FM.CATEGORIES[FM.CLIP_LABELS[c]], "category_idx": FM.CLIP_LABELS[c],
                         **{it: float(score[c, k]) for k, it in enumerate(ITEMS)}})
        if p["extra"]:
            task_rows.append({"subject": s, **{k: v.tolist() for k, v in p["extra"].items()}})
    df = pd.DataFrame(rows)
    sc = df[ITEMS].to_numpy()
    qc = {"n_nan": int(np.isnan(sc).sum()), "n_out_of_scale": int(((sc < 0) | (sc > 7)).sum())}
    cols = column_check(df)
    df, der = add_derived(df)
    conc = df[df.category_idx != FM.NEUTRAL_CLASS].groupby("subject")["concordant"].mean()
    if conc.mean() < MIN_CONCORDANCE:
        raise RatingsError(f"mean agreement {conc.mean():.3f} close to chance (1/8): wrong mapping")
    vdiff = df.assign(v=np.asarray(FM.CLIP_VALENCE)[df["clip"].to_numpy(int)]).groupby(["subject", "v"])["valence"].mean().unstack()
    meta = {"alignment": align, "columns": cols, "qc": qc, "derived": der,
            "concordance": {"mean": float(conc.mean()), "median": float(conc.median()),
                            "per_subject": conc.round(3).to_dict(),
                            "flagged_le_1_8": [int(s) for s in conc.index[conc <= 1 / 8]]},
            "valence_pos_gt_neg_fraction": float(((vdiff[1] - vdiff[-1]) > 0).mean()),
            "n_subjects": int(df["subject"].nunique())}
    return df, pd.DataFrame(task_rows), meta


def canonical_hash(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.sort_values(["subject", "clip"]).to_csv(buf, index=False, float_format="%.6g", na_rep="NA")
    return hashlib.sha256(buf.getvalue().encode()).hexdigest()


def write_outputs(df, task_df, meta, out_dir: Path, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta["sha256"] = canonical_hash(df)
    try:
        df.to_parquet(out_dir / "selfreport.parquet", index=False)
        if len(task_df):
            task_df.to_parquet(out_dir / "selfreport_task.parquet", index=False)
    except ImportError:                        # without pyarrow: CSV, same content and hash
        df.to_csv(out_dir / "selfreport.csv", index=False)
    (out_dir / "meta_selfreport.json").write_text(json.dumps(meta, indent=1, default=str))
    log(f"[ratings] {len(df)} rows, {df['subject'].nunique()} subjects -> {out_dir} (sha256 {meta['sha256'][:12]}...)")
    return meta


def verify_hash(meta: dict) -> None:
    if EXPECTED_RATINGS_SHA and not meta.get("synthetic") and meta["sha256"] != EXPECTED_RATINGS_SHA:
        raise RatingsError(f"hash of the ratings table {meta['sha256']} differs from the recorded one "
                           f"{EXPECTED_RATINGS_SHA}")


def ratings_dir() -> Path:
    return runtime.state_dir() / "selfreport"


def build_ratings(roots=None, out_dir: Path | None = None, synthetic: bool = False, log=print) -> dict:
    """Read the files, run the blocking checks, write the table and verify its hash."""
    out_dir = out_dir or ratings_dir()
    if synthetic:
        df, task_df, meta = build_table(synthetic_parsed(), log=log)
        meta["synthetic"] = True
    else:
        files = find_subject_files(roots)
        if not files:
            raise RatingsError("no After_remarks.mat/.pkl among the inputs: add the behavioral files of FACED "
                               "to the data package")
        parsed = {s: parse_after_remarks(read_any(p)) for s, p in files.items()}
        df, task_df, meta = build_table(parsed, log=log)
        meta["files"] = {"n": len(files), "formats": sorted({p.suffix for p in files.values()})}
        meta["stimuli_info"] = check_stimuli_info(roots)
    meta = write_outputs(df, task_df, meta, out_dir, log=log)
    verify_hash(meta)
    return meta


# ------------------------------------------------------------------ reading the table, synthetic ratings
_CACHE: dict = {}


def load_ratings(path: Path | None = None, synthetic: bool | None = None) -> pd.DataFrame:
    """Ratings table from the state; in synthetic mode it is generated on the fly."""
    synthetic = (os.environ.get("FACED_SYNTHETIC") == "1") if synthetic is None else synthetic
    key = (str(path), synthetic)
    if key in _CACHE:
        return _CACHE[key]
    if path is None:
        d = ratings_dir()
        path = d / "selfreport.parquet" if (d / "selfreport.parquet").exists() else d / "selfreport.csv"
    if Path(path).exists():
        df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    elif synthetic:
        df, _, _ = build_table(synthetic_parsed(), log=lambda *a: None)
    else:
        raise FileNotFoundError(f"ratings table {path} is missing: run build_ratings first")
    _CACHE[key] = df
    return df


def synthetic_parsed(n_subjects: int = FM.N_SUBJECTS, seed: int = 0, individual: float = 0.5) -> dict[int, dict]:
    """Plausible synthetic ratings: high ratings of the item of the clip category, valence following the
    valence of the clip, subject offsets, an individual component and noise; rows in order of presentation."""
    rng = np.random.default_rng(seed)
    clip_eff = rng.normal(0, 0.6, (28, 12))
    out = {}
    for s in range(n_subjects):
        srng = np.random.default_rng(seed * 10_000 + s)
        offs = srng.normal(0, 0.7, 12)
        sc = np.full((28, 12), 2.0) + clip_eff + offs
        for c in range(28):
            cat = FM.CLIP_LABELS[c]
            for it, k in ITEM_CATEGORY.items():
                if k == cat:
                    sc[c, ITEMS.index(it)] += 3.0
            sc[c, ITEMS.index("valence")] += 2.0 * FM.CLIP_VALENCE[c] + 1.5
            sc[c, ITEMS.index("arousal")] += 1.5 * (FM.CLIP_VALENCE[c] != 0)
        sc += individual * srng.normal(0, 1, (28, 12)) + srng.normal(0, 0.5, (28, 12))
        sc = np.clip(np.round(sc), 0, 7)
        rows = srng.permutation(28)                    # order of presentation
        out[s] = {"score": sc[rows], "trial": np.arange(1, 29), "vid": rows + 1, "extra": {},
                  "fields": {"score": "(28, 12)", "trial": "(28,)", "vid": "(28,)"}}
    return out
