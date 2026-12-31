"""EEG indices of the literature against the rating and the category of the music.

- Reliability (``d1``): agreement between halves of the listeners of the same piece (the same procedure as the choice
  of the label, with a bootstrap over pieces) for the indices, their composites and the rating; stability within
  participant between halves of the trials of the same category; differences between the reliability of the EEG and
  of the rating.
- Tests (``run_models``): mixed models fitted in R with lmerTest (REML, Satterthwaite), ``index ~ terms +
  (1 | subject) + (1 | audio)``, with the tests of :mod:`crossstim.bcmi.rating.tests`, Holm families and variants:
  standardization within participant across sessions, without ICA, relative power, without the two flagged
  participants, without the encoding held-out pieces, calibration only and the 27-channel montage.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from crossstim.bcmi.labels import split_half_rel
from crossstim.bcmi.rating.table import AX, EXPECTED, zgroup
from crossstim.bcmi.rating.tests import PAIRS, tests_for
from crossstim.bcmi.rstats import holm, rscript

N_SPLIT, N_BOOT = 100, 1000
SEED_SPLITS, SEED_BOOT = 26010, 26011
D1_VARS = ["Fmtheta", "FAA", "Palpha", "FbetaA", "Ftheta_lat", "Ftheta_lat_noF7F8", "valence_eeg", "arousal_eeg"]


def d1(
    D: pd.DataFrame, lab: pd.DataFrame, seed_split: int, seed_boot: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_mask = (
        lab.ft_usable
        & lab.audio_known
        & ((lab.dataset == "calibration") | (lab.segment == "s1"))
    ).to_numpy()
    B = D[base_mask].reset_index(drop=True)
    L = lab[base_mask].reset_index(drop=True)
    subs = np.array(sorted(B.subject.unique()))
    auds = np.array(sorted(L.audio_id.unique()))
    rs = np.random.default_rng(seed_split)
    splits = []
    for _ in range(N_SPLIT):
        h = np.zeros(len(subs), bool)
        h[rs.permutation(len(subs))[len(subs) // 2 :]] = True
        splits.append(h)
    rb = np.random.default_rng(seed_boot)
    W = np.vstack([np.ones(len(auds))] + [np.bincount(rb.integers(0, len(auds), len(auds)), minlength=len(auds)) for _ in range(N_BOOT)]).astype(float)
    vals = {v: B[v].to_numpy(float) for v in D1_VARS}
    vals["Y_valence"], vals["Y_arousal"] = (
        L.y_valence.to_numpy(float),
        L.y_arousal.to_numpy(float),
    )
    rel = {}
    for name, v in vals.items():
        m = np.isfinite(v)
        rel[name] = split_half_rel(
            v[m],
            L.subject.to_numpy()[m],
            L.audio_id.to_numpy()[m],
            L.run_id.to_numpy()[m],
            auds,
            W,
            splits,
            subs,
        )

    def ci(x: np.ndarray) -> tuple[float, float]:
        return float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))

    rows = []
    for name, r in rel.items():
        lo, hi = ci(r)
        rows.append(
            {
                "variable": name,
                "coherence": float(r[0]),
                "ci_lo": lo,
                "ci_hi": hi,
                "n_rows": int(np.isfinite(vals[name]).sum()),
            }
        )
    # within-subject stability: halves of the trials of each category, r between the 9 category means
    rng = np.random.default_rng(seed_split + 1)
    stab = []
    cat = L.cat_state.to_numpy(float)
    for name, v in vals.items():
        per = []
        for s in subs:
            m = (L.subject.to_numpy() == s) & np.isfinite(v) & np.isfinite(cat)
            vs, cs = v[m], cat[m]
            rr = []
            for _ in range(N_SPLIT):
                a_m, b_m = [], []
                for c in np.unique(cs):
                    ix = np.flatnonzero(cs == c)
                    if len(ix) < 2:
                        continue
                    p = rng.permutation(ix)
                    h = len(p) // 2
                    a_m.append(vs[p[:h]].mean())
                    b_m.append(vs[p[h:]].mean())
                if len(a_m) >= 3:
                    r = np.corrcoef(a_m, b_m)[0, 1]
                    rr.append(2 * r / (1 + r))
            if rr:
                per.append(float(np.nanmean(rr)))
        stab.append(
            {
                "variable": name,
                "within_subject_stability_median": float(np.nanmedian(per)),
                "n_subjects": len(per),
            }
        )
    T = pd.DataFrame(rows).merge(pd.DataFrame(stab), on="variable")
    comp = []
    for e_name, y_name in (("valence_eeg", "Y_valence"), ("arousal_eeg", "Y_arousal"), ("Fmtheta", "Y_valence"), ("FAA", "Y_valence"),
                           ("Palpha", "Y_arousal"), ("FbetaA", "Y_arousal")):
        dlt = rel[e_name] - rel[y_name]
        lo, hi = ci(dlt)
        comp.append(
            {
                "eeg": e_name,
                "beh": y_name,
                "diff": float(dlt[0]),
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
    return T, pd.DataFrame(comp)


def run_models(
    D: pd.DataFrame,
    variant: str,
    pairs: list,
    resp_map: dict,
    subset_rows: np.ndarray | None,
) -> list[dict]:
    """Fit all the tests of the pairs, with the response renamed by ``resp_map`` (index -> column)."""
    models, meta = [], []
    for index, ax in pairs:
        if index not in resp_map:
            continue
        for t in tests_for(index, ax):
            resp = resp_map[index] + ("_still" if t["resp"].endswith("_still") else "")
            if resp not in D:
                continue
            name = f"{index}__{ax}__{t['name']}"
            models.append({"name": name, "resp": resp, "terms": t["terms"], "coefs": [c["name"] for c in t["coefs"]], **({"subset": t["subset"]} if "subset" in t else {})})
            meta.append((name, index, ax, t))
    cols = (
        {"subject", "audio", "phase", "sess"}
        | {m["resp"] for m in models}
        | {x for m in models for x in m["terms"]}
        | {m["subset"] for m in models if "subset" in m}
    )
    dd = D if subset_rows is None else D[subset_rows]
    with tempfile.TemporaryDirectory() as tmp:
        data, sp, out = Path(tmp) / "d.csv", Path(tmp) / "s.json", Path(tmp) / "o.json"
        dd[sorted(cols)].to_csv(data, index=False, lineterminator="\n")
        sp.write_text(json.dumps({"models": models}), encoding="utf-8")
        r = rscript(["index_models.R", str(data), str(sp), str(out)])
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-3000:])
        res = json.loads(out.read_text(encoding="utf-8"))
    rows = []
    for name, index, ax, t in meta:
        fr = res[name]
        if fr.get("error"):
            rows.append(
                {
                    "variant": variant,
                    "index": index,
                    "axis": ax,
                    "test": t["name"],
                    "error": True,
                }
            )
            continue
        for c in t["coefs"]:
            v = fr["coefs"][c["name"]]
            rows.append({"variant": variant, "index": index, "axis": ax, "test": t["name"], "coef": c["name"], "n": fr["n"], "est": v["est"],
                         "se": v["se"], "df": v["df"], "t": v["t"], "p": v["p"], "singular": fr["singular"], "alpha_min": c["alpha"],
                         "expected_sign": EXPECTED.get((index, ax))})
    return rows


def family_of(index: str, test: str, coef: str) -> str:
    kind = (
        "composite"
        if index.endswith("_eeg")
        else ("secondary" if index.startswith("Ftheta_lat") else "primary")
    )
    part = (
        "expected" if (test.endswith("D3_ctrl") and coef.startswith("cat_")) else "main"
    )
    if kind == "composite":
        return (
            "composite_F"
            if test in ("D2i_ctrl", "D3_ctrl") and part == "main"
            else f"composite_{test}_{part}"
        )
    return f"{kind}_{test}_{part}"


def add_holm(T: pd.DataFrame) -> pd.DataFrame:
    T = T.copy()
    T["family"] = [
        family_of(i, t, c) for i, t, c in zip(T["index"], T.test, T.coef, strict=True)
    ]
    T["p_holm"] = np.nan
    for (_v, _f), g in T.groupby(["variant", "family"]):
        T.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    sign_ok = np.where(T.expected_sign.isna(), True, np.sign(T.est) == T.expected_sign)
    T["significant"] = (T.p_holm < 0.05) & sign_ok
    return T


def r_hat(D: pd.DataFrame) -> pd.DataFrame:
    """Marginal correlation (centered within session) between index and predictor of a test, without controls, on its rows."""
    out = []
    for index, ax in PAIRS:
        k = AX[ax]
        for t in tests_for(index, ax):
            for c in t["coefs"]:
                resp = t["resp"]
                m = np.isfinite(D[resp]) & np.isfinite(D[c["name"]])
                if "subset" in t:
                    m &= D[t["subset"]] == 1
                x = D.loc[m, c["name"]].to_numpy(float)
                xs = (
                    x
                    - pd.Series(x)
                    .groupby(D.loc[m, "sess"].to_numpy())
                    .transform("mean")
                    .to_numpy()
                )
                yv = D.loc[m, resp].to_numpy(float)
                r = np.corrcoef(xs, yv)[0, 1] if xs.std() > 0 else np.nan
                out.append(
                    {
                        "index": index,
                        "axis": ax,
                        "k": k,
                        "test": t["name"],
                        "coef": c["name"],
                        "r_hat": float(r),
                    }
                )
    return pd.DataFrame(out)


def c27_columns(D: pd.DataFrame, lab: pd.DataFrame, t27: pd.DataFrame) -> dict[str, str]:
    """Add the indices of the 27-channel montage to ``D`` (z within participant and session); returns the response map."""
    t27 = lab[["segment_id"]].merge(t27, on="segment_id", how="left")
    for suf, tag in (("", "c"), ("_still", "still")):
        for name in ("Fmtheta", "FAA", "Palpha", "FbetaA", "Ftheta_lat_noF7F8"):
            col = f"{name}_c27_{tag}"
            if col in t27:
                D[f"{name}_c27{suf}"] = zgroup(t27[col].to_numpy(float), D.sess.to_numpy())
        D[f"valence_eeg_c27{suf}"] = (D[f"Fmtheta_c27{suf}"] + D[f"FAA_c27{suf}"]) / 2
        D[f"arousal_eeg_c27{suf}"] = (D[f"FbetaA_c27{suf}"] - D[f"Palpha_c27{suf}"]) / 2
    return {i: f"{i}_c27" for i in ("Fmtheta", "FAA", "Palpha", "FbetaA", "Ftheta_lat_noF7F8", "valence_eeg", "arousal_eeg")}


def variants(D: pd.DataFrame, D2: pd.DataFrame, c27_map: dict[str, str] | None) -> list[tuple]:
    """Variants of the tests: ``(name, table, response map, row subset)``."""
    prim = {i: i for i, _ in PAIRS}
    jobs = [("primary", D, prim, None), ("z_subject", D2, prim, None),
            ("noica", D, {i: f"{i}_noica" for i in prim}, None),
            ("relative", D, {"Fmtheta": "Fmtheta_rel", "FAA": "FAA_rel", "Palpha": "Palpha_rel", "FbetaA": "FbetaA",
                             "Ftheta_lat": "Ftheta_lat_rel"}, None),
            ("no_flagged", D, prim, (D.flagged == 0).to_numpy()),
            ("no_encoding_heldout", D, prim, (D.in_encoding_heldout == 0).to_numpy()),
            ("cal_only", D, prim, (D.phase == "cal").to_numpy())]
    if c27_map:
        jobs.append(("c27", D, c27_map, None))
    return jobs
