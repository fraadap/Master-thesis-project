"""Data of the encoding analyses: presentations, alignment of repeated audio, tokens, kinematics and music features.

- Presentations: the segments with a stimulus (calibration and both training segments) of the 17 participants whose
  EEG and ratings follow the music, with a usable rating and a piece in the parameter table. The pieces held out for
  encoding (``configs/bcmi/encoding_heldout.yaml``) and the other segment of their trials form the test part, read
  only by the final test.
- Every presentation has 2 windows of 10 s, so K = 22 patch positions; the time of a position is the start of the
  patch from the start of the audio of the segment.
- Alignment groups: the copies of the same piece in the training session can have edges shifted by 0.25-1 s; the
  offset of every copy from a reference copy is estimated on the log RMS envelope (lags within +-1 s) and the copies
  are grouped by complete linkage with a spread below 0.25 s. Pairs of participants are formed only within a group.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml

from crossstim.bcmi import cursor as kin
from crossstim.bcmi import paths
from crossstim.bcmi.data.audio_identity import ENV_FS, ENV_LAG, ENV_N, sliding_xcorr, zs
from crossstim.bcmi.data.cache import raw100_dir
from crossstim.bcmi.encoding.corrca import Structure
from crossstim.bcmi.rating.data import parameter_keys

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K_POS = 22  # 2 windows x 11 patches per segment
STRATA = ("calibration", "training_s1", "training_s2")
LAGS = (0, 1, 2, 3)
MAX_SPREAD_S = 0.25


def token_dir(model: str, layer: int, init: str = "pretrained") -> Path:
    """Folder of the tokens of a model and layer (``<work>/derived/tokens/<model>_<init>/L<layer>``)."""
    return paths.work_root() / "derived" / "tokens" / f"{model}_{init}" / f"L{layer}"


# ------------------------------------------------------------------------------------------------ presentations
def presentations(lab: pd.DataFrame, p_final: pd.DataFrame) -> pd.DataFrame:
    """Presentations with a stimulus and their part (``dev``, ``test`` or ``purged``)."""
    keys = np.array(parameter_keys(lab))
    have = set(p_final.wav + "|" + p_final.segment)
    m = lab.ft_usable.to_numpy() & ~lab.flagged.to_numpy() & np.isin(keys, list(have))
    d = lab[m].copy()
    d["stim_key"] = keys[m]
    d["audio"] = d.group_audio.astype(str)
    d["trial"] = d.trial_key.astype(str)
    held = set(yaml.safe_load(paths.config("encoding_heldout.yaml").read_text(encoding="utf-8"))["audio_ids"])
    test = d.audio.isin(held).to_numpy()
    dev = ~test & ~d.trial.isin(set(d.trial[test])).to_numpy()
    d["part"] = np.where(dev, "dev", np.where(test, "test", "purged"))
    d["unit"] = d.stim_key.str.replace(".wav", "", regex=False)
    return d.reset_index(drop=True)


def _envelope(path: Path, t0: float) -> np.ndarray:
    x, fs = sf.read(path, always_2d=True)
    x = x.mean(axis=1)[int(t0 * fs) : int((t0 + 20.0) * fs)]
    hop = fs // ENV_FS
    k = len(x) // hop
    return np.log(np.sqrt((x[: k * hop].reshape(k, hop) ** 2).mean(axis=1)) + 1e-6)


def _offset(env_ref: np.ndarray, env_u: np.ndarray) -> tuple[float, float]:
    """(offset in s, correlation): the content of the reference at time t appears in ``u`` at t + offset."""
    nfft = 4096
    tf = np.fft.rfft(zs(env_ref[ENV_LAG : ENV_LAG + ENV_N])[::-1], nfft)[None, :]
    r = sliding_xcorr(tf, env_u[: ENV_N + 2 * ENV_LAG], ENV_N, nfft)[0]
    lag = int(np.argmax(r))
    return (lag - ENV_LAG) / ENV_FS, float(r[lag])


def groups_by_spread(offsets: np.ndarray, max_spread: float) -> np.ndarray:
    """Complete linkage in 1-D: sorted offsets, a new group when the gap from the first of the group reaches ``max_spread``."""
    order = np.argsort(offsets, kind="stable")
    lab = np.empty(len(offsets), int)
    g, first = 0, None
    for i in order:
        if first is not None and offsets[i] - first >= max_spread:
            g += 1
            first = None
        if first is None:
            first = offsets[i]
        lab[i] = g
    return lab


def audio_offsets(d: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Offset of every copy of a piece from its reference copy (most presentations) and the alignment groups."""
    from crossstim.bcmi.data.audio_identity import stimulus_files

    path_of = {(ph, f.name): f for ph in paths.PHASES for f in stimulus_files(ph)}
    d = d[~d.audio.str.startswith("trial:")]
    units = units[~units.audio_id.str.startswith("orphan:")].copy()
    pres = d.groupby("unit").size()
    units = units[units.unit.isin(pres.index)].assign(n_presentations=lambda x: x.unit.map(pres))
    rows = []
    for aid, g in units.groupby("audio_id"):
        g = g.sort_values(["n_presentations", "unit"], ascending=[False, True])
        ref = g.iloc[0]
        if len(g) == 1:
            rows.append({"unit": ref.unit, "audio_id": aid, "ref_unit": ref.unit, "offset_s": 0.0, "corr_env": 1.0,
                         "n_presentations": int(ref.n_presentations)})
            continue

        def env_of(u):
            return _envelope(path_of[(u.phase, u.wav)], 20.0 if u.segment == "seg2" else 0.0)

        e_ref = env_of(ref)
        for u in g.itertuples():
            off, r = (0.0, 1.0) if u.unit == ref.unit else _offset(e_ref, env_of(u))
            rows.append({"unit": u.unit, "audio_id": aid, "ref_unit": ref.unit, "offset_s": off, "corr_env": r,
                         "n_presentations": int(u.n_presentations)})
    t = pd.DataFrame(rows)
    t["align_group"] = ""
    for aid, g in t.groupby("audio_id"):
        lab = groups_by_spread(g.offset_s.to_numpy(), MAX_SPREAD_S)
        ref_lab = lab[(g.unit == g.ref_unit).to_numpy()][0]
        t.loc[g.index, "align_group"] = [aid if li == ref_lab else f"{aid}~g{li}" for li in lab]
    return t


# ------------------------------------------------------------------------------------------------ token index
@dataclass
class TokenIndex:
    """One row per presentation and its K positions."""

    rows: pd.DataFrame
    t_pos: np.ndarray  # (n_pres, K) patch start in s from the start of the audio of the segment

    @property
    def n(self) -> int:
        return len(self.rows)


def build_index(d: pd.DataFrame, tokens: Path, offsets: pd.DataFrame) -> TokenIndex:
    """Index of the presentations ``d`` from the window tables of the token files of ``tokens``."""
    d = d.copy()
    grp = dict(zip(offsets.unit, offsets.align_group, strict=True))
    # orphan presentations (truncated WAV) keep their trial-level identity: no partner
    d["group"] = [a if a.startswith("trial:") else grp[u] for a, u in zip(d.audio, d.unit, strict=True)]
    d["stratum"] = np.where(d.dataset == "calibration", "calibration", "training_" + d.segment.astype(str))
    win_idx, t_pos = {}, {}
    for run, g in d.groupby("run_id", sort=False):
        z = np.load(tokens / run.split("_", 1)[0] / f"{run}.npz", allow_pickle=False)
        wt = json.loads(str(z["win_table"]))
        starts = z["patch_t0_seg"]
        pos: dict[str, list[int]] = {}
        for i, w in enumerate(wt):
            pos.setdefault(w["segment_id"], []).append(i)
        for idx, seg in zip(g.index, g.segment_id, strict=True):
            ws = sorted(pos[seg], key=lambda i: wt[i]["t0_seg_s"])
            if len(ws) != 2:
                raise ValueError(f"{run} {seg}: {len(ws)} windows, expected 2")
            win_idx[idx], t_pos[idx] = ws, np.concatenate([starts[ws[0]], starts[ws[1]]])
    d["win_idx"] = [win_idx[i] for i in d.index]
    cols = ["run_id", "segment_id", "subject", "dataset", "segment", "audio", "unit", "group", "stratum", "part", "trial",
            "stim_key", "win_idx"]
    return TokenIndex(rows=d[cols].reset_index(drop=True), t_pos=np.stack([t_pos[i] for i in d.index]))


def index() -> TokenIndex:
    """Index of the presentations from the labels, the parameter table and the REVE tokens of layer 22; the offsets
    of the copies of every piece are computed once and kept in ``<work>/derived/encoding/audio_offsets.csv``."""
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    d = presentations(lab, pd.read_parquet(paths.derived("music", "p_final.parquet")))
    f = paths.derived("encoding", "audio_offsets.csv")
    if not f.exists():
        audio_offsets(d, pd.read_csv(paths.derived("audio", "audio_units.csv"))).to_csv(f, index=False)
    return build_index(d, token_dir("reve-base", 22), pd.read_csv(f))


def structure(rows: pd.DataFrame) -> Structure:
    return Structure(subject=pd.factorize(rows.subject, sort=True)[0], group=pd.factorize(rows.group)[0],
                     stratum=pd.Categorical(rows.stratum, categories=STRATA).codes.astype(int))


def select(idx: TokenIndex, parts: tuple[str, ...] = ("dev",), allow_test: bool = False) -> pd.DataFrame:
    if "test" in parts and not allow_test:
        raise PermissionError("test rows are read only by the final test (allow_test=True)")
    return idx.rows[idx.rows.part.isin(parts)]


def load_raw(idx: TokenIndex, tokens: Path, parts: tuple[str, ...] = ("dev",), allow_test: bool = False) -> np.ndarray:
    """``(n, K, D)`` float32 tokens without normalization (channel, then dimension), in the order of :func:`select`."""
    sel = select(idx, parts, allow_test)
    out = None
    for run, g in sel.groupby("run_id", sort=False):
        tok = np.load(Path(tokens) / run.split("_", 1)[0] / f"{run}.npz", allow_pickle=False)["tokens"]
        n, c, p, e = tok.shape
        flat = tok.transpose(0, 2, 1, 3).reshape(n, p, c * e).astype(np.float32)
        if out is None:
            out = np.empty((len(sel), K_POS, c * e), np.float32)
        for i, ws in zip(g.index, g.win_idx, strict=True):
            out[sel.index.get_loc(i)] = np.concatenate([flat[ws[0]], flat[ws[1]]])
    return out


def motor_rows(rows: pd.DataFrame, tokens: Path) -> np.ndarray:
    """``(n, K, 20)`` movement regressors per patch (vx, vy, speed, acceleration; lags -2..+2) computed within trial."""
    out = np.empty((len(rows), K_POS, 20))
    for run, g in rows.groupby("run_id", sort=False):
        phase = run.split("_", 1)[0]
        wt = json.loads(str(np.load(tokens / phase / f"{run}.npz", allow_pickle=False)["win_table"]))
        t0 = np.array([wt[w]["t0_run_s"] + kin.STEP_S * k for ws in g.win_idx for w in ws for k in range(11)])
        fs, x, y = kin.cursor(raw100_dir(), phase, run)
        series, _, ep100 = kin.run_kinematics(x, y, fs)
        R = kin.patch_regressors(series, ep100, t0)
        for j, i in enumerate(g.index):
            out[rows.index.get_loc(i)] = R[j * K_POS : (j + 1) * K_POS]
    return out


# ------------------------------------------------------------------------------------------------ music features
def unit_source(stim_key: str, dataset: str) -> tuple[str, str, float]:
    """(WAV path, clip identifier, offset in s) of a unit ``stim_key`` (``"1-6_3.wav|seg2"``, ``"hvha12.wav|all"``)."""
    wav, seg = stim_key.split("|")
    path = paths.data_root() / paths.DATASETS[dataset] / "stimuli" / wav
    return str(path), f"{dataset}__{wav.replace('.wav', '')}", 20.0 if seg == "seg2" else 0.0


def patch_windows(idx: TokenIndex) -> tuple[list[tuple[str, float]], np.ndarray, dict[str, str]]:
    """Windows of 1 s of the WAVs needed by all presentations, positions and lags: (table, index (n, K, 4), clip of a WAV)."""
    lag_s = kin.STEP_S * np.array(LAGS)
    starts_of: dict[str, set] = {}
    pres, clip = [], {}
    for i, r in enumerate(idx.rows.itertuples()):
        wav, cid, off = unit_source(r.stim_key, r.dataset)
        st = np.round(off + idx.t_pos[i][:, None] - lag_s[None, :], 4)
        starts_of.setdefault(wav, set()).update(st.ravel().tolist())
        pres.append((wav, st))
        clip[wav] = cid
    table = [(w, float(t)) for w in sorted(starts_of) for t in sorted(starts_of[w])]
    pos = {k: i for i, k in enumerate(table)}
    index = np.array([[[pos[(w, float(t))] for t in row] for row in st] for w, st in pres], np.int32)
    return table, index, clip


def window_means(frames: np.ndarray, frame_hz: float, starts: np.ndarray, length_s: float = 1.0) -> np.ndarray:
    """Mean of the frames ``(..., T, D)`` along T in the windows ``[t, t + length]``; 0 outside the WAV."""
    T = frames.shape[-2]
    t_frame = np.arange(T) / frame_hz
    cs = np.concatenate([np.zeros((*frames.shape[:-2], 1, frames.shape[-1])),
                         np.cumsum(frames, axis=-2, dtype=np.float64)], axis=-2)
    out = np.zeros((len(starts), *frames.shape[:-2], frames.shape[-1]), np.float32)
    for i, t in enumerate(starts):
        a, b = np.searchsorted(t_frame, t), np.searchsorted(t_frame, t + length_s)
        if b > a:
            out[i] = ((cs[..., b, :] - cs[..., a, :]) / (b - a)).astype(np.float32)
    return out


def build_feature_tables(idx: TokenIndex, families: tuple[str, ...], mert_dir: Path | None = None) -> dict[str, Path]:
    """Feature tables of the music per window of 1 s: ``mert95`` (13 layers), ``e4`` (10 dynamic parameters) and
    ``f0extra`` (mean envelope and mean rise of the envelope), saved under ``<work>/derived/encoding/features``."""
    from crossstim.bcmi.encoding import music_features
    from crossstim.bcmi.positive_control import wav_envelope

    table, index, clip = patch_windows(idx)
    groups: dict[str, list[tuple[int, float]]] = {}
    for i, (w, t) in enumerate(table):
        groups.setdefault(w, []).append((i, t))
    out = {}
    for fam in families:
        if fam == "mert95":
            from crossstim.bcmi.encoding import mert

            model, _meta = mert.load_mert(mert_dir)
            feats = np.zeros((len(table), mert.N_LAYERS, mert.DIM), np.float16)
            for w, items in groups.items():
                ii, st = np.array([i for i, _ in items]), np.array([t for _, t in items])
                feats[ii] = mert.window_means(mert.wav_hidden_states(model, Path(w)), st).astype(np.float16)
        elif fam == "e4":
            notes_dir = paths.work_root() / "derived" / "music" / "notes"
            feats = np.zeros((len(table), len(music_features.DYNAMIC)), np.float32)
            for w, items in groups.items():
                ii, st = np.array([i for i, _ in items]), np.array([t for _, t in items])
                feats[ii] = music_features.wav_features(Path(w), notes_dir / f"{clip[w]}.csv", st)
        elif fam == "f0extra":
            feats = np.zeros((len(table), 2), np.float32)
            for w, items in groups.items():
                ii, st = np.array([i for i, _ in items]), np.array([t for _, t in items])
                env, on = wav_envelope(Path(w), sfreq_out=100)
                feats[ii] = window_means(np.stack([env, on], 1)[None], 100.0, st)[:, 0]
        else:
            raise ValueError(fam)
        f = paths.derived("encoding", "features", f"{fam}.npz")
        np.savez(f, feats=feats, idx=index, run_id=idx.rows.run_id.to_numpy().astype(str),
                 segment_id=idx.rows.segment_id.to_numpy().astype(str), lags=np.array(LAGS))
        out[fam] = f
    return out


def features(rows: pd.DataFrame, family: str) -> tuple[np.ndarray, np.ndarray]:
    """``(table (n_windows, ...), index (n, K, 4))`` of a family for the presentations ``rows``."""
    z = np.load(paths.derived("encoding", "features", f"{family}.npz"), allow_pickle=False)
    pos = {k: i for i, k in enumerate(zip(z["run_id"].astype(str), z["segment_id"].astype(str), strict=True))}
    return z["feats"], z["idx"][[pos[(r, s)] for r, s in zip(rows.run_id, rows.segment_id, strict=True)]]


def static_design(rows: pd.DataFrame, p_final: pd.DataFrame) -> np.ndarray:
    """Static parameters of the piece of every presentation (scale, nominal register, high arousal, deviations within
    category of the measured parameters), z-scored per phase over the pieces present: ``(n, P)``."""
    from crossstim.bcmi.music.parameters import FEATS

    pf = p_final.set_index(p_final.wav + "|" + p_final.segment).reindex(rows.stim_key)
    ds, keys = rows.dataset.to_numpy(), rows.stim_key.to_numpy()

    def zs_by_dataset(M: np.ndarray) -> np.ndarray:
        out = np.zeros_like(M, dtype=float)
        for d in np.unique(ds):
            m = ds == d
            u = pd.DataFrame(M[m]).groupby(keys[m]).first()
            mu, sd = u.mean().to_numpy(), u.std(ddof=0).replace(0, 1).to_numpy()
            out[m] = (M[m] - mu) / sd
        return out

    nom = zs_by_dataset(np.c_[pd.get_dummies(pf.scale_type).to_numpy(float), pf.register_nom.to_numpy(float),
                              pf.arousal_high.to_numpy(float)])
    within = zs_by_dataset(pf[[f"{f}_within" for f in FEATS]].to_numpy(float))
    return np.c_[nom, within]


def load_store(rows: pd.DataFrame, families: list[str], p_final: pd.DataFrame) -> dict:
    """Feature store of the families: wide families as (table, index), the others expanded per position and lag."""
    store = {}
    for fam in set(families) | {"f0extra"}:
        if fam == "mp":
            P = static_design(rows, p_final)
            store["mp"] = torch.as_tensor(np.repeat(P[:, None, :], K_POS, axis=1), dtype=torch.float64, device=DEVICE)
        else:
            table, ix = features(rows, fam)
            t = torch.as_tensor(table, device=DEVICE)
            i = torch.as_tensor(ix, dtype=torch.long, device=DEVICE)
            store[fam] = (t, i) if fam in ("clap", "mert95", "mert330") else t[i].double()
    return store
