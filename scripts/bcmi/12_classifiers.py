"""Classifiers of the emotional quadrant from the EEG alone (thesis figure of the classifiers) and the held-out test.

Usage:
    python scripts/bcmi/12_classifiers.py features --workers 8      # SR and PW features (no labels)
    python scripts/bcmi/12_classifiers.py battery --workers 14      # injected signals: primary schemes
    python scripts/bcmi/12_classifiers.py ladder --workers 14       # feature reduction, category within subject
    python scripts/bcmi/12_classifiers.py run --phase 2 --workers 14  # nested CV of the seven models
    python scripts/bcmi/12_classifiers.py run --phase 3 --workers 14  # category within subject on CW@L2
    python scripts/bcmi/12_classifiers.py report
    python scripts/bcmi/12_classifiers.py lockbox --workers 14        # once, on the held-out pieces
"""

from __future__ import annotations

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.classifiers import battery as BT
from crossstim.bcmi.classifiers import core as C
from crossstim.bcmi.classifiers import features as F
from crossstim.bcmi.classifiers import lockbox as L
from crossstim.bcmi.classifiers import phase as PH

OUT = paths.work_root() / "derived" / "classifiers"
BATTERY = OUT / "battery"


def load_state() -> dict:
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    trf = pd.read_parquet(paths.derived("trials", "trials_fixed.parquet"))
    sr = pd.read_parquet(OUT / "sr.parquet")
    pw = pd.read_parquet(OUT / "pw.parquet")
    sr_meta = json.loads((OUT / "sr_columns.json").read_text(encoding="utf-8"))
    pw_meta = json.loads((OUT / "pw_columns.json").read_text(encoding="utf-8"))
    roles = pd.read_csv(paths.config("segment_audio_ids.csv"))[["segment_id", "role"]]
    pf = pd.read_parquet(paths.derived("music", "p_final.parquet"))
    return C.load(lab, trf, sr, sr_meta, pw, pw_meta, pf, roles)


def _init() -> None:
    PH.init_state(load_state())


def _linit() -> None:
    L.init_state(load_state())


def _binit() -> None:
    BT.init_state(load_state(), BATTERY / "params.json")


def _validation(valid: str) -> str:
    return "loso" if valid == "loso" else "within"


def _tune(specs: list[tuple], workers: int) -> None:
    with ProcessPoolExecutor(max_workers=workers, initializer=_binit) as ex:
        BT.tune(ex, specs, BATTERY / "params.json")


def _fp(chosen: pd.DataFrame, workers: int, tag: str) -> pd.DataFrame:
    """Tuning of the controls and of the secondary contrast, then the kinematic false positives."""
    specs = []
    for c in chosen.itertuples():
        va = "cw" if c.primary_scheme.startswith("CW") else c.validation
        specs += [s for m in BT.MODELS for s in (("SR", va, m, c.target, "ctrl"), (c.primary_scheme, va, m, c.target, "secondary"))]
    _tune(list(dict.fromkeys(specs)), workers)
    with ProcessPoolExecutor(max_workers=workers, initializer=_binit) as ex:
        F = BT.false_positives(ex, chosen, BATTERY / f"{tag}_fp.parquet", workers)
    F.to_csv(paths.reports("classifiers", f"{tag}_false_positives.csv"), index=False)
    print(F.round(4).to_string(index=False))
    return F


def cmd_battery(workers: int) -> None:
    BATTERY.mkdir(parents=True, exist_ok=True)
    _tune([(sc, va, m, t, "eeg") for t in C.TARGETS for sc, va in BT.SCHEMES for m in BT.MODELS], workers)
    zero = [(sc, va, m, t, "positive", "literature", 0.0) for t in C.TARGETS for sc, va in BT.SCHEMES for m in BT.MODELS]

    def conds_at(r, pairs):
        return [(sc, va, m, t, "positive", d, r) for t in C.TARGETS for sc, va in BT.SCHEMES for m in BT.MODELS for d in BT.DIRS
                if (t, _validation(va)) in pairs]

    with ProcessPoolExecutor(max_workers=workers, initializer=_binit) as ex:
        Z = BT.summarise(BT.run_conditions(ex, zero, BT.pos_rep, BT.N_ZERO, lambda k, f: False, BATTERY / "zero.parquet", workers))
        Z.to_csv(paths.reports("classifiers", "battery_zero.csv"), index=False)
        if (Z.successes > BT.ZERO_MAX).any():
            print(Z[Z.successes > BT.ZERO_MAX].to_string(index=False))
            print("more than 5/100 successes without signal: the battery stops here")
            return
        T, ch = BT.sensitivity(ex, conds_at, {(t, v) for t in C.TARGETS for v in ("within", "loso")}, BATTERY, "positive", workers)
    T.to_csv(paths.reports("classifiers", "battery_sensitivity.csv"), index=False)
    ch.to_csv(paths.reports("classifiers", "battery_primary_scheme.csv"), index=False)
    print(ch.to_string(index=False))
    _fp(ch[ch.status == "chosen"], workers, "battery")


def cmd_ladder(workers: int) -> None:
    BATTERY.mkdir(parents=True, exist_ok=True)
    t = BT.LADDER_TARGET
    decisions = []
    for lv in BT.LEVELS:
        names = [(f"{sc}@{lv}", va) for sc, va in BT.LADDER_SCHEMES]
        _tune([(n, va, m, t, "eeg") for n, va in names for m in BT.MODELS], workers)
        zero = [(n, va, m, t, "positive", "literature", 0.0) for n, va in names for m in BT.MODELS]

        def conds_at(r, pairs, names=names):
            return [(n, va, m, t, "positive", d, r) for n, va in names for m in BT.MODELS for d in BT.DIRS]

        with ProcessPoolExecutor(max_workers=workers, initializer=_binit) as ex:
            Z = BT.summarise(BT.run_conditions(ex, zero, BT.pos_rep, BT.N_ZERO, lambda k, f: False,
                                               BATTERY / f"ladder_{lv}_zero.parquet", workers))
            T, ch = BT.sensitivity(ex, conds_at, {(t, "within")}, BATTERY, f"ladder_{lv}", workers, Z)
        pd.concat([T, Z]).to_csv(paths.reports("classifiers", f"ladder_{lv}.csv"), index=False)
        decisions.append(ch.assign(level=lv))
        print(ch.to_string(index=False))
        if (ch.status == "chosen").any():
            _fp(ch[ch.status == "chosen"], workers, "ladder")
            break
    pd.concat(decisions).to_csv(paths.reports("classifiers", "ladder_primary_scheme.csv"), index=False)


def cmd_features(workers: int) -> None:
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    runs = sorted(lab.run_id.unique())
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(F.sr_run, runs))
        pw_rows = [r for x in ex.map(F.pw_run, runs) for r in x]
    cols = [f"{n}__{st}" for n in F.de_names() for st in F.SR_STATS]
    S = pd.DataFrame(np.vstack([r[1] for r in res]), columns=cols)
    S.insert(0, "segment_id", [i for r in res for i in r[0]])
    lab[["segment_id"]].merge(S, on="segment_id", how="left").to_parquet(OUT / "sr.parquet", index=False)
    (OUT / "sr_columns.json").write_text(json.dumps({"columns": cols, "series": {c: c.split("__")[0] for c in cols}}),
                                         encoding="utf-8")
    bp_cols, sig_cols = F.pw_columns()
    pd.DataFrame(pw_rows).to_parquet(OUT / "pw.parquet", index=False)
    (OUT / "pw_columns.json").write_text(json.dumps({"columns": bp_cols + sig_cols}), encoding="utf-8")


def cmd_run(phase: int, workers: int) -> None:
    S = load_state()
    jobs = PH.jobs(phase, S)
    folder = OUT / f"phase{phase}"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (folder / ("_".join(map(str, j[1:])) + ".pkl")).exists()]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        for j, r in zip(todo, ex.map(PH.study_job, todo), strict=True):
            (folder / ("_".join(map(str, j[1:])) + ".pkl")).write_bytes(pickle.dumps(r))
            print(j, round(r["inner_logloss"], 4), flush=True)


def cmd_report() -> None:
    S = load_state()
    PH.init_state(S)
    rows = []
    for phase in (2, 3):
        recs: dict[tuple, list] = {}
        for f in sorted((OUT / f"phase{phase}").glob("*.pkl")):
            r = pickle.loads(f.read_bytes())
            recs.setdefault((r["target"], r["scheme"], r["valid"], r["model"]), []).append(r)
        for (t, scheme, valid, model), R in recs.items():
            row, _per = PH.summarise_config(t, scheme, valid, model, R, S, PH._G["T"][t])
            row.pop("_bins", None)
            rows.append({"phase": phase, **row})
    pd.DataFrame(rows).to_csv(paths.reports("classifiers", "summary.csv"), index=False)


def cmd_lockbox(workers: int) -> None:
    import warnings

    warnings.filterwarnings("ignore")
    S = load_state()
    rows, pvals = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_linit) as ex:
        for test in L.TESTS:
            y = S["T"][test[0]]
            R = L.run_test(ex, S, test, y, False)
            row, per, _null = L.evaluate(S, R, y)
            per.to_csv(paths.reports("classifiers", f"lockbox_{'_'.join(test)}.csv"), index=False)
            rows.append(row)
            pvals.append(row["p_perm"])
    T = pd.DataFrame(rows)
    T["p_holm"] = L.holm(np.array(pvals))
    T.to_csv(paths.reports("classifiers", "lockbox.csv"), index=False)
    print(T[["target", "scheme", "valid", "model", "ba_minus_chance_mean", "ba_minus_chance_ci_lo",
             "ba_minus_chance_ci_hi", "p_perm", "p_holm"]].round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["features", "battery", "ladder", "run", "report", "lockbox"])
    ap.add_argument("--phase", type=int, default=2, choices=[2, 3])
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    {"features": lambda: cmd_features(a.workers), "battery": lambda: cmd_battery(a.workers),
     "ladder": lambda: cmd_ladder(a.workers), "run": lambda: cmd_run(a.phase, a.workers), "report": cmd_report,
     "lockbox": lambda: cmd_lockbox(a.workers)}[a.cmd]()


if __name__ == "__main__":
    main()
