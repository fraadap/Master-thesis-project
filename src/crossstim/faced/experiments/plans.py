"""Jobs of the FACED benchmark, grouped by the section of the thesis that reports them.

Every function returns the list of jobs behind one result. The seeds, folds, permutations and draws are those
of the runs reported in the thesis. The notebooks run the sections in order; a job shared by two sections
(the same job id) runs once.

Seeds: 0-4 (or 0-2) for most networks; CBraMod uses 3407, 1, 2, since its official code uses 3407, and so do
the compact networks trained with their original methodology; the reproduction of REVE uses the seeds 42-51.
"""
from __future__ import annotations

from ..splits import n_folds
from .jobs import Job
from .registry import RECIPE_CONFIGS, RECIPE_DEFAULT, RECIPE_MARGIN, RECIPE_STUDY, RECIPE_VARIANTS

SEEDS5 = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]
SEEDS_3407 = [3407, 1, 2]
REVE_SEEDS = list(range(42, 52))
# Subjects with amplitudes above 2000 microvolts in the released data: six training subjects and one test subject.
LARGE_ARTIFACT_SUBJECTS = [3, 4, 23, 30, 56, 64, 120]
# Prior estimate of the duration of a REVE job on a T4 GPU, minutes.
REVE_MIN = {"split_fm": 45, "split_fm_lco": 35, "split_fm_sizematched": 35, "split_fm_within": 80, "lnso10_lco": 55}


def _folds(protocol):
    return range(n_folds(protocol))


def train(config, protocols, seeds, task="emo9", draws=(None,), **kw) -> list[Job]:
    """One job per protocol, draw, fold and seed."""
    out = []
    for p in protocols:
        job_kw = dict(kw)
        if config.startswith("reve") and "est_min" not in job_kw:
            job_kw["est_min"] = REVE_MIN.get(p, 45)
        for d in draws:
            for f in _folds(p):
                for s in seeds:
                    out.append(Job("train", config, p, f, s, task, draw=d, **job_kw))
    return out


def perms(config, protocol, indices, seed=0, task="emo9", **kw) -> list[Job]:
    """Models retrained with a permuted clip-to-label map, one per index and fold."""
    return [Job("train", config, protocol, f, seed, task, perm=k, **kw) for k in indices for f in _folds(protocol)]


def sizematched(config, seeds, draws, perm_indices=(), protocol="split_fm_sizematched", **kw) -> list[Job]:
    """Size-matched protocol: seeds x draws x clip folds, plus models with permuted labels (draw 0, seed 0)."""
    jobs = train(config, [protocol], seeds, draws=draws, **kw)
    jobs += [Job("train", config, protocol, f, 0, draw=draws[0], perm=k, **kw)
             for k in perm_indices for f in _folds(protocol)]
    return jobs


def border_and_random(config, seeds, n_draws, one_seed_per_draw=False, protocol="split_fm") -> list[Job]:
    """Border channels against random non-border channels, on the full band and between 4 and 30 Hz.
    The full band with all channels is the base job of the same seed."""
    jobs = []
    for s in seeds:
        jobs += [Job("train", config, protocol, 0, s, band=[4, 30]),
                 Job("train", config, protocol, 0, s, drop="border8"),
                 Job("train", config, protocol, 0, s, band=[4, 30], drop="border8")]
    for d in range(n_draws):
        for s in ([seeds[d % len(seeds)]] if one_seed_per_draw else seeds):
            jobs += [Job("train", config, protocol, 0, s, drop=f"rand8_d{d}"),
                     Job("train", config, protocol, 0, s, band=[4, 30], drop=f"rand8_d{d}")]
    return jobs


def bands(config, band_list, seeds, protocol="split_fm", **kw) -> list[Job]:
    return [Job("train", config, protocol, 0, s, band=b, **kw) for b in band_list for s in seeds]


# =============================================================== Chapter 5: hyperparameters and reproduction
def hyperparameter_search() -> list[Job]:
    """Optuna studies of the tuned compact networks and of the LoRA variant of CBraMod (two shards each)."""
    from .hpo import N_TRIALS
    return [Job("hpo", study, n_trials=N_TRIALS[study], shard=k) for study in N_TRIALS for k in range(2)]


def reve_recipe_selection() -> list[Job]:
    """Three variants of the official REVE recipe on the published split (seeds 42-44) and the choice on the
    validation set. The variants have their own configuration names, so the choice is never applied to them."""
    seeds = REVE_SEEDS[:3]
    jobs = [Job("train", c, "split_fm", 0, s, est_min=55) for c in (RECIPE_DEFAULT, *RECIPE_VARIANTS) for s in seeds]
    cands = {c: [Job("train", c, "split_fm", 0, s).job_id for s in seeds] for c in (RECIPE_DEFAULT, *RECIPE_VARIANTS)}
    jobs.append(Job("select", RECIPE_STUDY, depends_on=[i for ids in cands.values() for i in ids],
                    overrides={"candidate_jobs": cands, "default": RECIPE_DEFAULT, "margin": RECIPE_MARGIN}))
    return jobs


def reproduction() -> list[Job]:
    """Foundation models on the published split: CBraMod with three seeds, REVE with ten."""
    return train("cbramod_ft_official", ["split_fm"], SEEDS_3407) + train("reve_base", ["split_fm"], REVE_SEEDS)


# =============================================================== Section 6.2: the benchmark
def shared_clips() -> list[Job]:
    """Table of the nine-class performance with shared clips."""
    J = [Job("train", "const_majority", "split_fm", 0)]
    J += train("de_asym_lr", ["split_fm"], [0]) + train("de_asym_lr_zsub", ["split_fm"], [0])
    J += train("tsception_ea", ["split_fm"], SEEDS5) + train("tsception_ding_ea", ["split_fm"], SEEDS_3407)
    J += train("eegnet_lawhern_ea", ["split_fm"], SEEDS_3407) + train("eegnet_ea", ["split_fm"], SEEDS5)
    J += train("reve_base", ["split_fm"], REVE_SEEDS) + train("reve_base_lora16", ["split_fm"], SEEDS3)
    J += train("cbramod_ft_official", ["split_fm"], SEEDS_3407) + train("cbramod_lora_r2", ["split_fm"], SEEDS3)
    return J


def unseen_clips() -> list[Job]:
    """Leave-clip-out with the 23 test subjects of the published split."""
    J = [Job("train", "const_majority", "split_fm_lco", f) for f in _folds("split_fm_lco")]
    J += train("de_asym_lr", ["split_fm_lco"], [0], n_perm=100)
    J += train("de_asym_lr_zsub", ["split_fm_lco"], [0], n_perm=100)
    J += train("tsception_ea", ["split_fm_lco"], SEEDS5) + train("tsception_ding_ea", ["split_fm_lco"], SEEDS_3407)
    J += train("eegnet_lawhern_ea", ["split_fm_lco"], SEEDS_3407) + train("eegnet_ea", ["split_fm_lco"], SEEDS5)
    J += train("reve_base", ["split_fm_lco"], SEEDS3) + train("reve_base_lora16", ["split_fm_lco"], SEEDS3)
    J += train("cbramod_ft_official", ["split_fm_lco"], SEEDS5) + train("cbramod_lora_r2", ["split_fm_lco"], SEEDS5)
    return J


def ten_folds() -> list[Job]:
    """All 123 subjects in ten subject folds, with shared clips and with leave-clip-out."""
    J = train("const_majority", ["lnso10"], [0]) + train("de_asym_lr", ["lnso10"], [0])
    J += train("de_asym_lr_zsub", ["lnso10"], [0]) + train("tsception_ea", ["lnso10"], SEEDS3)
    J += train("de_asym_lr_zsub", ["lnso10_lco"], [0], n_perm=20)
    J += train("tsception_ea", ["lnso10_lco"], SEEDS3)
    J += train("eegnet_lawhern_ea", ["lnso10_lco"], [3407], est_min=20)
    J += train("reve_base", ["lnso10_lco"], [0])
    J += train("cbramod_lora_r2", ["lnso10_lco"], [0]) + train("cbramod_ft_official", ["lnso10_lco"], [3407])
    return J


def protocol_ladder() -> list[Job]:
    """Seen-subject protocol: the test subjects also train on two of the three windows of each clip."""
    J = train("de_asym_lr_zsub", ["split_fm_within"], [0])
    J += train("tsception_ding_ea", ["split_fm_within"], SEEDS3)
    J += train("eegnet_lawhern_ea", ["split_fm_within"], SEEDS3)
    J += train("cbramod_ft_official", ["split_fm_within"], SEEDS_3407)
    J += train("reve_base", ["split_fm_within"], SEEDS3)
    return J


def window_length() -> list[Job]:
    """Windows of 2 and 4 s in the leave-clip-out protocol (the 10 s windows are in ``unseen_clips``)."""
    J = train("de_asym_lr_zsub_w4", ["split_fm_lco"], [0]) + train("de_asym_lr_zsub_w2", ["split_fm_lco"], [0])
    J += train("tsception_ding_ea_w4", ["split_fm_lco"], SEEDS3)
    J += train("tsception_ding_ea_w2", ["split_fm_lco"], SEEDS3)
    J += train("eegnet_lawhern_ea_w4", ["split_fm_lco"], SEEDS_3407)
    J += train("cbramod_ft_official_w4", ["split_fm_lco"], SEEDS_3407)
    J += train("reve_base_w4", ["split_fm_lco"], SEEDS3, est_min=60)
    return J


def pretraining() -> list[Job]:
    """CBraMod from pretrained and random weights, with the official recipe and with the warm-up; the two-phase
    recipe as a robustness check; REVE from random weights."""
    J = train("cbramod_scratch_ft", ["split_fm"], SEEDS_3407)
    J += train("cbramod_scratch_ft_warmup", ["split_fm", "split_fm_lco"], SEEDS_3407)
    J += train("cbramod_ft_official_warmup", ["split_fm", "split_fm_lco"], SEEDS_3407)
    J += train("cbramod_twophase_pre", ["split_fm", "split_fm_lco"], SEEDS_3407)
    J += train("reve_base_scratch", ["split_fm", "split_fm_lco"], SEEDS3)
    return J


def alignment() -> list[Job]:
    """Per-subject alignment: Euclidean alignment, z-score of the features or of the signal, and the variants
    estimated on the seen clips only. The per-subject batch normalization statistics are evaluated inside the
    jobs of the tuned TSception."""
    J = train("tsception_noalign", ["split_fm"], SEEDS5)
    J += train("eegnet_lawhern", ["split_fm", "split_fm_lco"], SEEDS_3407)
    J += train("cbramod_lora_r2_ea", ["split_fm", "split_fm_lco"], SEEDS3)
    J += train("cbramod_lora_r2_zsub", ["split_fm"], SEEDS3)
    J += train("reve_base_ea", ["split_fm"], SEEDS3) + train("reve_base_zsub", ["split_fm"], SEEDS3)
    for tag, fit in (("zsubseen", "seen"), ("zsubneutral", "neutral")):
        J += train("de_asym_lr_zsub", ["split_fm_lco", "lnso10_lco"], [0], overrides={"tag": tag, "zsub_fit": fit})
    J += train("tsception_ding_ea", ["split_fm_lco"], SEEDS_3407, overrides={"tag": "easeen", "ea_fit": "seen"})
    J += train("eegnet_lawhern_ea", ["split_fm_lco"], SEEDS_3407, overrides={"tag": "easeen", "ea_fit": "seen"})
    return J


# =============================================================== Section 6.2.3: memorization of the clip
def permuted_labels() -> list[Job]:
    """Models retrained with a permuted clip-to-label map. The classical features run their permutations
    inside the jobs of ``unseen_clips`` and ``ten_folds``."""
    J = perms("tsception_ea", "split_fm_lco", range(10), seed=0)
    J += perms("tsception_ding_ea", "split_fm_lco", range(10), seed=3407)
    J += perms("eegnet_lawhern_ea", "split_fm_lco", range(10), seed=3407)
    J += perms("cbramod_lora_r2", "split_fm_lco", range(3), seed=0)
    J += perms("reve_base", "split_fm_lco", range(2), seed=0, est_min=35)
    J += perms("tsception_ea", "lnso10_lco", [0], seed=0)
    J += perms("eegnet_lawhern_ea", "lnso10_lco", [0], seed=3407, est_min=20)
    return J


def size_matched() -> list[Job]:
    """Size-matched protocol with its permuted-label models. The term BA_full comes from the shared-clip jobs,
    which also evaluate each set T_k."""
    J = sizematched("tsception_ea", SEEDS5, draws=[0, 1], perm_indices=range(10))
    J += [Job("train", "de_asym_lr_zsub", "split_fm_sizematched", f, 0, draw=d, n_perm=50)
          for d in (0, 1) for f in _folds("split_fm_sizematched")]
    J += sizematched("eegnet_lawhern_ea", SEEDS_3407, draws=[0], perm_indices=range(10))
    J += sizematched("cbramod_lora_r2", SEEDS3, draws=[0], perm_indices=range(2))
    J += sizematched("reve_base", SEEDS3, draws=[0], perm_indices=range(2), est_min=35)
    J += sizematched("tsception_ea", [0], draws=[0], perm_indices=[0], protocol="lnso10_sizematched")
    J += [Job("train", "de_asym_lr_zsub", "lnso10_sizematched", f, 0, draw=0, n_perm=20)
          for f in _folds("lnso10_sizematched")]
    return J


def clip_identity() -> list[Job]:
    """Which of the 28 clips a test subject is watching (published split)."""
    J = train("de_asym_lr_zsub", ["split_fm"], [0], task="clip28")
    J += train("tsception_ea", ["split_fm"], SEEDS3, task="clip28")
    J += train("tsception_ding_ea", ["split_fm"], SEEDS3, task="clip28")
    J += train("eegnet_lawhern_ea", ["split_fm"], SEEDS3, task="clip28")
    J += train("cbramod_ft_official", ["split_fm"], SEEDS_3407, task="clip28")
    J += train("reve_base", ["split_fm"], SEEDS3, task="clip28")
    return J


# =============================================================== Section 6.2.4: where the clip signature lies
def band_ablations() -> list[Job]:
    """High-pass filters at 1, 2 and 4 Hz and single bands, on the shared-clip protocol; leave-clip-out above 4 Hz."""
    high = [[1, 47], [2, 47], [4, 47]]
    J = bands("cbramod_lora_r2", high + [[0, 4], [0, 30]], SEEDS3)
    J += train("cbramod_lora_r2", ["split_fm_lco"], SEEDS3, band=[4, 47])
    J += bands("eegnet_lawhern_ea", [[4, 47], [0, 4]], SEEDS_3407) + bands("eegnet_lawhern_ea", [[1, 47], [2, 47], [0, 30]], SEEDS3)
    J += train("eegnet_lawhern_ea", ["split_fm_lco"], SEEDS_3407, band=[4, 47])
    J += bands("tsception_ea", high + [[0, 4], [0, 30]], SEEDS3)
    J += bands("reve_base", high + [[0, 4], [0, 30], [4, 30]], SEEDS3, est_min=80)
    return J


def channel_ablations() -> list[Job]:
    """Border channels against matched random channels, and the frontal and temporal halves of the border."""
    J = border_and_random("tsception_ea", SEEDS5, n_draws=5)
    J += border_and_random("cbramod_lora_r2", SEEDS3, n_draws=3, one_seed_per_draw=True)
    J += border_and_random("eegnet_lawhern_ea", SEEDS_3407, n_draws=3, one_seed_per_draw=True)
    J += [Job("train", "cbramod_lora_r2", "split_fm", 0, s, drop=d) for d in ("frontal4", "temporal4") for s in SEEDS3]
    J += [Job("train", "cbramod_lora_r2", "split_fm", 0, SEEDS3[k], drop=f"rand4_d{k}") for k in range(3)]
    R = "reve_base"
    J += [Job("train", R, "split_fm", 0, s, drop="border8", est_min=45) for s in SEEDS3]
    J += [Job("train", R, "split_fm", 0, s, drop=d, est_min=45) for d in ("frontal4", "temporal4") for s in SEEDS3]
    J += [Job("train", R, "split_fm", 0, SEEDS3[k], drop=f"rand4_d{k}", est_min=45) for k in range(3)]
    J += [Job("train", R, "split_fm", 0, SEEDS3[k], drop=f"rand8_d{k}", est_min=45) for k in range(3)]
    J += [Job("train", R, "split_fm", 0, s, band=[4, 30], drop="border8", est_min=45) for s in SEEDS3]
    J += [Job("train", R, "split_fm", 0, SEEDS3[k], band=[4, 30], drop=f"rand8_d{k}", est_min=45) for k in range(3)]
    return J


def disgust_and_artifacts() -> list[Job]:
    """Checks on DE with z-score: recall of disgust without the band 30-45 Hz and without the border channels,
    against random channels; exclusion of the subjects with large artifacts and clipping at +-200 microvolts."""
    D = "de_asym_lr_zsub"
    nohigh = {"tag": "nohigh", "drop_bands": [4]}
    J = []
    for p in ("lnso10_lco", "split_fm_lco"):
        J += train(D, [p], [0], overrides=dict(nohigh))
        J += train(D, [p], [0], drop="border8") + train(D, [p], [0], drop="border8", overrides=dict(nohigh))
        for d in range(3):
            J += train(D, [p], [0], drop=f"rand8_d{d}") + train(D, [p], [0], drop=f"rand8_d{d}", overrides=dict(nohigh))
    for tag, ov in (("noart7", {"exclude_subjects": LARGE_ARTIFACT_SUBJECTS}), ("clip200", {"clip_uv": 200.0})):
        J += train(D, ["split_fm", "split_fm_lco"], [0], overrides={"tag": tag, **ov})
    return J


# =============================================================== Sections 6.2.6 and 6.2.7: valence and self-reports
def binary_valence() -> list[Job]:
    """Positive against negative categories, neutral clips excluded."""
    v = "val2"
    J = [Job("train", "const_majority", "split_fm", 0, task=v)]
    J += [Job("train", "const_majority", "split_fm_lco", f, task=v) for f in _folds("split_fm_lco")]
    J += train("de_asym_lr", ["split_fm"], [0], task=v) + train("de_asym_lr", ["split_fm_lco"], [0], task=v, n_perm=100)
    J += train("de_asym_lr_zsub", ["split_fm", "split_fm_lco"], [0], task=v)
    J += train("tsception_ea", ["split_fm", "split_fm_lco"], SEEDS3, task=v)
    J += train("eegnet_lawhern_ea", ["split_fm_lco"], SEEDS_3407, task=v)
    J += train("reve_base", ["split_fm", "split_fm_lco"], SEEDS3, task=v)
    J += train("cbramod_ft_official", ["split_fm", "split_fm_lco"], SEEDS3, task=v)
    J += train("de_asym_lr_zsub", ["lnso10_lco"], [0], task=v) + train("de_asym_lr", ["lnso10_lco"], [0], task=v)
    J += train("tsception_ea", ["lnso10_lco"], [0], task=v)
    return J


SR_PRIMARY = ["sr_val_bin", "sr_aro_bin"]


def self_reports() -> list[Job]:
    """Decoders trained on the self-report ratings, with the controls trained on the individual deviations
    permuted within each clip (internal permutations for DE, one permuted model per fold for the networks)."""
    D, T, C, R, E = "de_asym_lr_zsub", "tsception_ding_ea", "cbramod_ft_official", "reve_base", "eegnet_lawhern_ea"
    J = []
    for t in SR_PRIMARY:
        J += train(D, ["lnso10_lco", "split_fm_lco"], [0], task=t, n_perm=50)
        J += train(T, ["split_fm_lco"], SEEDS3, task=t) + perms(T, "split_fm_lco", [0], task=t)
        J += train(T, ["lnso10_lco"], [0], task=t) + perms(T, "lnso10_lco", [0], task=t)
        J += train(C, ["split_fm_lco"], SEEDS_3407, task=t) + perms(C, "split_fm_lco", [0], seed=3407, task=t)
        J += train(C, ["lnso10_lco"], [3407], task=t)
        J += train(R, ["split_fm_lco"], SEEDS3, task=t) + perms(R, "split_fm_lco", [0], task=t, est_min=35)
        J += train(E, ["split_fm_lco"], SEEDS_3407, task=t)
    J += train(D, ["split_fm_lco", "lnso10_lco"], [0], task="sr_argmax8")
    J += train(T, ["split_fm_lco"], [0], task="sr_argmax8")
    J += train(C, ["split_fm_lco"], SEEDS_3407, task="sr_argmax8")
    J += train(R, ["split_fm_lco"], SEEDS3, task="sr_argmax8")
    J += train(E, ["split_fm_lco"], SEEDS_3407, task="sr_argmax8")
    J += train(D, ["split_fm_lco"], [0], task="sr_val_bintr", n_perm=20) + train(T, ["split_fm_lco"], [0], task="sr_val_bintr")
    return J


# =============================================================== notebooks
NOTEBOOK_SECTIONS = {
    "01_benchmark": ["reve_recipe_selection", "reproduction", "shared_clips", "unseen_clips", "ten_folds",
                     "protocol_ladder", "window_length", "pretraining", "alignment"],
    "02_stimulus_controls": ["permuted_labels", "size_matched", "clip_identity", "band_ablations",
                             "channel_ablations", "disgust_and_artifacts"],
    "03_valence_self_reports": ["binary_valence", "self_reports"],
}
SECTIONS = {name: globals()[name] for names in NOTEBOOK_SECTIONS.values() for name in names}
SECTIONS["hyperparameter_search"] = hyperparameter_search


def build_plan(sections: list[str], with_hpo: bool = False) -> list[Job]:
    """Jobs of the given sections in order, without duplicates. With ``with_hpo`` the Optuna studies are
    rerun first and the configurations tuned by them wait for their results; otherwise the hyperparameters
    selected for the thesis (``crossstim/faced/hpo_best``) are used."""
    from .registry import get_config
    jobs = hyperparameter_search() if with_hpo else []
    hpo_ids = {j.config: [] for j in jobs}
    for j in jobs:
        hpo_ids[j.config].append(j.job_id)
    select_id = f"select__{RECIPE_STUDY}" if "reve_recipe_selection" in sections else None
    seen = {j.job_id for j in jobs}
    for name in sections:
        for j in SECTIONS[name]():
            if j.job_id in seen:
                continue
            if j.kind == "train":
                study = get_config(j.config).hpo_study
                if with_hpo and study in hpo_ids:
                    j.depends_on = [*j.depends_on, *hpo_ids[study]]
                if select_id and j.config in RECIPE_CONFIGS:   # REVE waits for the choice of the recipe
                    j.depends_on = [*j.depends_on, select_id]
            seen.add(j.job_id)
            jobs.append(j)
    return jobs
