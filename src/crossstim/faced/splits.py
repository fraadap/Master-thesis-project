"""Deterministic evaluation protocols, with assertions against leakage.

- ``split_fm``: subjects 1-80 for training, 81-100 for validation and 101-123 for testing (ids 0-79,
  80-99, 100-122), all clips everywhere. This is the published split of CBraMod and REVE ("shared clips").
- ``split_fm_lco``: the same subjects with three folds of clips (leave-clip-out). In each fold one third
  of the clips of every category is excluded from training and validation; the test subjects are
  evaluated on the clips that remained in training ("seen") and on the excluded ones ("unseen").
- ``split_fm_sizematched``: the subjects and validation set of ``split_fm_lco``, but every training subject
  contributes a random subset of clips, different for each subject, with the size and per-category
  composition of the leave-clip-out fold. The excluded clips of the fold (T_k) are thus seen by about
  two thirds of the training subjects. Testing is on the same examples as the "unseen" condition.
- ``split_fm_within``: the subjects of ``split_fm``, but the test subjects also enter training with two of
  the three 10 s windows of each clip, and are tested on the remaining one (fold k = window k).
- ``lnso10`` and its ``_lco`` and ``_sizematched`` versions: ten consecutive folds of subjects covering all
  123 subjects (nine of 12 and one of 15); 10% of the training subjects form the validation set. With
  clips, fold = 3 * subject fold + clip fold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import meta as FM

PROTOCOLS = ("split_fm", "split_fm_lco", "lnso10", "lnso10_lco", "split_fm_sizematched", "lnso10_sizematched",
             "split_fm_within")
WITHIN_SEGMENT_S = 10.0           # split_fm_within: three segments of 10 s per clip
SIZEMATCHED = ("split_fm_sizematched", "lnso10_sizematched")
N_CLIP_FOLDS = 3
N_SUBJ_FOLDS = 10


@dataclass
class Split:
    protocol: str
    fold: int
    train_subjects: list[int]
    val_subjects: list[int]
    test_subjects: list[int]
    train_clips: list[int]           # clips used for training and validation
    unseen_clips: list[int] = field(default_factory=list)  # empty unless leave-clip-out
    shared_stimuli: bool = True
    # size-matched protocols only: training clips of each subject and held-out clips T_k
    train_clips_per_subject: dict | None = None
    heldout_clips: list[int] = field(default_factory=list)
    draw: int | None = None
    all_clips: list[int] = field(default_factory=list)   # clips of the task (alignment of the test subjects)
    within_segment: int | None = None   # split_fm_within only: test segment of the test subjects

    @property
    def is_sizematched(self) -> bool:
        return self.train_clips_per_subject is not None

    def subject_train_clips(self, s: int) -> list[int]:
        return list(self.train_clips_per_subject[s]) if self.is_sizematched else list(self.train_clips)

    def n_train_trials(self) -> int:
        return sum(len(self.subject_train_clips(s)) for s in self.train_subjects)

    @property
    def is_lco(self) -> bool:
        return len(self.unseen_clips) > 0

    def eval_conditions(self) -> dict[str, list[int]]:
        """Test conditions: ``all`` for shared clips, ``seen`` and ``unseen`` for leave-clip-out, ``tk{k}``
        for the size-matched protocols."""
        if self.is_lco:
            return {"seen": list(self.train_clips), "unseen": list(self.unseen_clips)}
        if self.is_sizematched:
            return {f"tk{self.clip_fold}": list(self.heldout_clips)}
        return {"all": list(self.train_clips)}

    @property
    def clip_fold(self) -> int:
        return self.fold % N_CLIP_FOLDS if self.protocol.startswith("lnso10") else self.fold

    def to_dict(self):
        return asdict(self)


def n_folds(protocol: str) -> int:
    return {"split_fm": 1, "split_fm_lco": N_CLIP_FOLDS, "lnso10": N_SUBJ_FOLDS,
            "lnso10_lco": N_SUBJ_FOLDS * N_CLIP_FOLDS, "split_fm_sizematched": N_CLIP_FOLDS, "split_fm_within": 3,
            "lnso10_sizematched": N_SUBJ_FOLDS * N_CLIP_FOLDS}[protocol]


def clip_fold_assignment(clip_labels=FM.CLIP_LABELS, n_folds: int = N_CLIP_FOLDS) -> np.ndarray:
    """Clip folds: the k-th clip of every category goes to fold k; of the four neutral clips, the i-th
    goes to fold i % 3 (two, one and one)."""
    idx = FM.clip_index_in_category(clip_labels)
    return np.array([i % n_folds for i in idx])


def heldout_sets(clip_labels=FM.CLIP_LABELS, task_clips=None) -> dict[int, list[int]]:
    """T_k of every clip fold k, i.e. the unseen clips of the leave-clip-out fold."""
    cf = clip_fold_assignment(clip_labels)
    tc = range(len(clip_labels)) if task_clips is None else task_clips
    return {k: [c for c in sorted(tc) if cf[c] == k] for k in range(N_CLIP_FOLDS)}


def sizematched_subsets(subjects, pool: list[int], n_per_stratum: dict, strata: dict, heldout: list[int],
                        seed_key: tuple, max_tries: int = 1000) -> tuple[dict, int]:
    """Random subset of clips for every subject, with ``n_per_stratum[c]`` clips of category ``c``.

    Different for each subject and deterministic given ``seed_key``. The draw is repeated until every
    clip of ``heldout`` is seen by at least one subject; with 80 subjects the first draw always succeeds,
    the loop only matters for tests with few subjects.
    """
    by_st: dict = {}
    for c in pool:
        by_st.setdefault(strata[c], []).append(c)
    for st, n in n_per_stratum.items():
        assert len(by_st.get(st, [])) >= n, f"category {st}: {len(by_st.get(st, []))} clips < {n}"
    for attempt in range(max_tries):
        out = {}
        for s in subjects:
            rng = np.random.default_rng((97531, *seed_key, attempt, int(s)))
            pick = [c for st, n in n_per_stratum.items() for c in rng.choice(sorted(by_st[st]), n, replace=False)]
            out[int(s)] = sorted(int(c) for c in pick)
        covered = set().union(*out.values()) if out else set()
        if set(heldout) <= covered:
            return out, attempt
    raise AssertionError("cannot cover T_k: too few subjects")


def _lnso_folds(subject_ids: list[int], n: int = N_SUBJ_FOLDS) -> list[list[int]]:
    """Consecutive partition: floor(N / n) subjects per fold, the last fold takes the rest (123 -> 9 x 12 + 15)."""
    ids = sorted(subject_ids)
    n_per = len(ids) // n
    return [ids[k * n_per:(k + 1) * n_per] if k < n - 1 else ids[k * n_per:] for k in range(n)]


def make_split(protocol: str, fold: int = 0, task_clips: list[int] | None = None,
               subjects_present: list[int] | None = None, clip_labels=FM.CLIP_LABELS,
               n_subjects: int = FM.N_SUBJECTS, draw: int = 0, max_subjects: int | None = None) -> Split:
    """``max_subjects`` (smoke tests only) truncates the subject lists before any per-subject draw."""
    if protocol in SIZEMATCHED:
        return _make_sizematched(protocol, fold, task_clips, subjects_present, clip_labels, n_subjects,
                                 draw, max_subjects)
    sp = _make_split(protocol, fold, task_clips, subjects_present, clip_labels, n_subjects)
    if max_subjects:
        k = max_subjects
        sp = Split(sp.protocol, sp.fold, sp.train_subjects[:k], sp.val_subjects[:max(1, k // 2)],
                   sp.test_subjects[:max(1, k // 2)], sp.train_clips, sp.unseen_clips,
                   all_clips=sp.all_clips, within_segment=sp.within_segment)
    return sp


def _make_sizematched(protocol, fold, task_clips, subjects_present, clip_labels, n_subjects, draw,
                      max_subjects) -> Split:
    lco = make_split(protocol.replace("_sizematched", "_lco"), fold, task_clips, subjects_present, clip_labels,
                     n_subjects, max_subjects=max_subjects)
    lab = np.asarray(clip_labels)
    pool = sorted(lco.train_clips + lco.unseen_clips)
    n_per = {int(c): int((lab[lco.train_clips] == c).sum()) for c in sorted(set(lab[lco.train_clips]))}
    strata = {int(c): int(lab[c]) for c in pool}
    per_subj, _ = sizematched_subsets(lco.train_subjects, pool, n_per, strata, lco.unseen_clips, (fold, draw))
    sp = Split(protocol, fold, lco.train_subjects, lco.val_subjects, lco.test_subjects, lco.train_clips,
               unseen_clips=[], train_clips_per_subject=per_subj, heldout_clips=list(lco.unseen_clips),
               draw=draw, all_clips=pool)
    check_sizematched(sp, lco, clip_labels)
    return sp


def check_sizematched(sp: Split, lco: Split, clip_labels=FM.CLIP_LABELS) -> dict:
    """Same subjects, same number and per-category composition of training clips as the leave-clip-out
    fold, and every clip of T_k seen by at least one training subject. Returns the coverage of T_k."""
    lab = np.asarray(clip_labels)
    assert sp.train_subjects == lco.train_subjects and sp.val_subjects == lco.val_subjects \
        and sp.test_subjects == lco.test_subjects, "subjects differ from the leave-clip-out fold"
    assert sp.heldout_clips == lco.unseen_clips
    want = sorted(lab[lco.train_clips].tolist())
    for s in sp.train_subjects:
        cl = sp.train_clips_per_subject[s]
        assert len(set(cl)) == len(cl) == len(lco.train_clips), f"sub{s}: {len(cl)} clips"
        assert sorted(lab[cl].tolist()) == want, f"sub{s}: per-category composition differs"
    assert sp.n_train_trials() == lco.n_train_trials(), "number of training trials differs from leave-clip-out"
    cov = coverage(sp)
    missing = [c for c, n in cov.items() if n == 0]
    assert not missing, f"clips of T_k never seen in training: {missing}"
    return cov


def coverage(sp: Split) -> dict:
    """Number of training subjects that see each clip of T_k."""
    return {c: sum(c in sp.train_clips_per_subject[s] for s in sp.train_subjects) for c in sp.heldout_clips}


def _make_split(protocol: str, fold: int = 0, task_clips: list[int] | None = None,
                subjects_present: list[int] | None = None, clip_labels=FM.CLIP_LABELS,
                n_subjects: int = FM.N_SUBJECTS) -> Split:
    task_clips = list(range(len(clip_labels))) if task_clips is None else sorted(task_clips)
    all_ids = list(range(n_subjects))
    present = set(all_ids if subjects_present is None else subjects_present)
    assert 0 <= fold < n_folds(protocol), f"fold {fold} out of range for {protocol}"

    if protocol in ("split_fm", "split_fm_lco", "split_fm_within"):
        assert n_subjects == FM.N_SUBJECTS, "split_fm is defined only for the 123 subjects of FACED"
        tr, va, te = all_ids[:80], all_ids[80:100], all_ids[100:]
        clip_fold = fold if protocol == "split_fm_lco" else None
    else:
        sf = fold // N_CLIP_FOLDS if protocol == "lnso10_lco" else fold
        folds = _lnso_folds(all_ids)
        te = folds[sf]
        rest = [s for s in all_ids if s not in te]
        rng = np.random.default_rng(7919 + sf)
        n_val = int(round(0.1 * len(rest)))
        va = sorted(rng.choice(rest, size=n_val, replace=False).tolist())
        tr = [s for s in rest if s not in va]
        clip_fold = fold % N_CLIP_FOLDS if protocol == "lnso10_lco" else None

    tr, va, te = ([s for s in x if s in present] for x in (tr, va, te))
    if clip_fold is None:
        train_clips, unseen = task_clips, []
    else:
        cf = clip_fold_assignment(clip_labels)
        unseen = [c for c in task_clips if cf[c] == clip_fold]
        train_clips = [c for c in task_clips if cf[c] != clip_fold]
    sp = Split(protocol, fold, tr, va, te, train_clips, unseen, shared_stimuli=True, all_clips=list(task_clips),
               within_segment=fold if protocol == "split_fm_within" else None)
    check_split(sp, clip_labels)
    return sp


def check_split(sp: Split, clip_labels=FM.CLIP_LABELS) -> None:
    tr, va, te = set(sp.train_subjects), set(sp.val_subjects), set(sp.test_subjects)
    assert tr and te, "empty split"
    assert not (tr & va), f"LEAKAGE of subjects train/val: {sorted(tr & va)}"
    assert not (tr & te), f"LEAKAGE of subjects train/test: {sorted(tr & te)}"
    assert not (va & te), f"LEAKAGE of subjects val/test: {sorted(va & te)}"
    if sp.is_lco:
        inter = set(sp.train_clips) & set(sp.unseen_clips)
        assert not inter, f"LEAKAGE of clips train/unseen: {sorted(inter)}"
        lab = np.asarray(clip_labels)
        # every class among the unseen clips must also have seen clips, otherwise it is never learned
        assert set(lab[sp.unseen_clips]) <= set(lab[sp.train_clips]), "class without training clips"


def check_windows_in_split(win_subjects, win_clips, allowed_subjects, allowed_clips, where: str) -> None:
    """No window outside its split."""
    ws, wc = np.asarray(win_subjects), np.asarray(win_clips)
    bad_s = set(np.unique(ws)) - set(allowed_subjects)
    bad_c = set(np.unique(wc)) - set(allowed_clips)
    assert not bad_s, f"LEAKAGE in {where} windows: subjects not allowed {sorted(bad_s)}"
    assert not bad_c, f"LEAKAGE in {where} windows: clips not allowed {sorted(bad_c)}"


def permute_clip_labels(clip_labels, seed: int, task_clips: list[int] | None = None) -> np.ndarray:
    """Permuted clip-to-label map: the clips are reassigned to the classes at random, keeping the number
    of clips of each class. Clips excluded from the task (label -1) stay excluded."""
    lab = np.asarray(clip_labels).copy()
    idx = np.array(task_clips if task_clips is not None else np.where(lab >= 0)[0])
    rng = np.random.default_rng(424_242 + seed)
    lab[idx] = lab[idx][rng.permutation(len(idx))]
    return lab
