<div align="center">

# Beyond Seen Stimuli

### Do EEG emotion decoders read emotions, or do they recognize the stimulus?

Cross-stimulus generalization of EEG emotion decoders and foundation models<br>
MSc thesis in Computer Science, Sapienza University of Rome, 2026

[![MSc thesis](https://img.shields.io/badge/MSc%20thesis-Sapienza%202026-822433)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![MNE](https://img.shields.io/badge/MNE--Python-EEG-1F5E96)](https://mne.tools)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

</div>

<p align="center">
  <img src="assets/core_idea.png" alt="Standard evaluation against a BCMI in use" width="100%">
</p>
<p align="center"><sub>
In the standard evaluation the test subjects watch the same clips used for training, so recognizing the clip is
enough to return its label. A brain-computer music interface generates music that never existed before, and only a
real reading of the emotion can work on it.
</sub></p>

EEG emotion decoders, foundation models included, are evaluated on **new subjects** who watch the **same stimuli**
seen in training. This thesis evaluates them on **stimuli never seen in training**, the condition in which an
affective brain-computer music interface has to work. On 123 subjects of FACED the ranking of the decoders reverses:
the foundation models that lead on seen clips fall to or close to chance on new ones, and controls with permuted labels, a probe
of the clip identity and size-matched training show that most of their accuracy is **memory of the clip**, carried
by slow EEG activity.

## Key results

| | |
|---|---|
| **0.588 → 0.111** | Balanced accuracy of CBraMod on nine emotions, from seen to unseen clips (23 test subjects). Chance is 0.111. |
| **+44.5 points** | What CBraMod with LoRA keeps above chance on seen clips when trained with permuted labels, which carry no emotion. |
| **0.598** | Balanced accuracy of CBraMod in telling which of 28 clips a subject is watching, almost its accuracy on the emotion (0.588). |
| **78%** | Share of the loss of CBraMod with LoRA under a 4 Hz high-pass filter that already occurs at 1 Hz: the clip signature lies in slow activity. |
| **0.166** | Best decoder on unseen clips with all 123 subjects: handcrafted differential entropy features with per-subject standardization, ahead of REVE by 3.3 points and of CBraMod with LoRA by 4.2. |
| **74.2%** | Music → EEG encoding on 68 held-out pieces of the affective BCMI, against a ceiling of 82.1% set by the other listeners. |

## The ranking reverses on unseen clips

<p align="center">
  <img src="assets/seen_vs_unseen_clips.png" alt="Balanced accuracy on seen and unseen clips" width="100%">
</p>
<p align="center"><sub>
Each segment goes from the accuracy on clips seen in training (filled) to the accuracy on clips excluded from it
(hollow), for the same test subjects. CBraMod goes from 0.59 to chance with 23 test subjects, while the simplest
decoder, differential entropy features with per-subject z-score, keeps the highest value on unseen clips.
</sub></p>

## Accuracy on seen clips is mostly memory of the clip

<p align="center">
  <img src="assets/accuracy_decomposition.png" alt="Decomposition of the accuracy above chance" width="100%">
</p>
<p align="center"><sub>
Accuracy above chance split into memorization of the clip (yellow, seen clips with permuted labels), emotion beyond
memorization (orange, true minus permuted labels) and generalization to unseen clips (blue). For EEGNet, CBraMod and
REVE memorization is almost the whole accuracy.
</sub></p>

## Two case studies

<table>
<tr>
<td width="50%" valign="top">

### FACED benchmark

123 subjects, 28 video clips, nine emotion categories.

- **Decoders:** differential entropy features with a linear model, EEGNet, TSception, CBraMod (full fine-tuning
  and LoRA) and REVE, reproduced on the published split.
- **Protocols:** shared clips, leave-clip-out on the same test subjects, ten subject folds, a ladder from seen
  subject to unseen clip.
- **Controls:** permuted labels, size-matched training, a probe of the clip identity, band and channel ablations,
  per-subject alignment, binary valence and labels from the ratings of each subject.

</td>
<td width="50%" valign="top">

### Affective BCMI

The corpus of Daly et al.: listeners rating generated piano music with a continuous cursor.

- **The EEG follows the music:** forward temporal response functions in 17 of 19 listeners, and the piece
  playing identified among three in 82% of the trials.
- **Encoding:** MERT features of the audio predict the response shared by the listeners.
- **The emotional reading does not separate** from the music and from the hand: without the cursor movement the
  decoded valence falls from 0.21 to 0.01.
- **Inversion** from a target emotion to musical parameters, searched with TPE and MAP-Elites.

</td>
</tr>
</table>

<p align="center">
  <img src="assets/bcmi_architecture.png" alt="Architecture of the affective BCMI" width="85%">
</p>
<p align="center"><sub>
The affective BCMI examined link by link: an encoding model from the music to the EEG, an emotion reader from the
EEG to valence and arousal, and an inversion that proposes the musical parameters for a target emotion.
</sub></p>

## Under the hood

| Area | What is used |
|---|---|
| EEG processing | MNE-Python, ICA with Picard and ICLabel, Welch spectra, differential entropy, Euclidean alignment |
| Deep learning | PyTorch, braindecode, EEGNet, TSception, LoRA, a REVE recipe with StableAdamW |
| Foundation models | CBraMod, REVE and LaBraM for the EEG, MERT for the music |
| Classical ML | scikit-learn, LightGBM, XGBoost, CatBoost, Optuna (nested cross-validation, TPE) |
| Statistics | hierarchical bootstrap, permutation tests, corrected resampled t-test, Holm correction, mixed models in R (lme4) |
| Music | piano transcription of the stimuli, a Python twin of the stimulus generator, MAP-Elites, FluidSynth rendering |
| Engineering | resumable Kaggle notebooks on two GPUs, deterministic training, checksummed weights, tests without data |

## Repository

```
src/crossstim/
    faced/             data, splits, models, training, experiments, self-reports, analysis
    bcmi/              data, preprocessing, labels, rating decoding, classifiers, encoding, inversion
    stats.py           statistics shared by both case studies
    plotting.py        figure style shared by both case studies
notebooks/faced/       three training notebooks and one analysis notebook
scripts/bcmi/          the numbered steps of the BCMI case study
scripts/faced/         packing of the FACED data and download of the CBraMod weights
configs/bcmi/          frozen inputs: exclusions, generator constants, held-out pieces, audio identities
r/                     mixed models in R
tests/                 tests that run without data
```

## Getting started

```bash
pip install -e ".[faced,dev]"     # FACED benchmark
pip install -e ".[bcmi,dev]"      # affective BCMI
pytest -q
```

The repository contains code and configuration only: no data, derived files or model weights.

<details>
<summary><b>Data and model weights</b></summary>
<br>

| Resource | Source | Used by |
|---|---|---|
| FACED, preprocessed release | Synapse `syn50614194`, folder `Processed_data` | `scripts/faced/pack_faced.py` |
| Daly et al., calibration session | OpenNeuro `ds002722` | BCMI |
| Daly et al., training session | OpenNeuro `ds002724` | BCMI |
| Daly et al., generator code | OpenNeuro `ds002723`, folder `code` (only `training.mid` is read) | BCMI, generator twin |
| CBraMod weights | Hugging Face `weighting666/CBraMod` | FACED, BCMI encoding |
| REVE-Base weights and position bank | Hugging Face `brain-bzh/reve-base`, `brain-bzh/reve-positions` | FACED, BCMI encoding |
| LaBraM-Base weights | repository of the authors, `935963004/LaBraM` | BCMI encoding |
| MERT-v1-95M | Hugging Face `m-a-p/MERT-v1-95M` | BCMI encoding |

The SHA-256 of every checkpoint is checked before loading. The BCMI code reads the datasets from `BCMI_DATA`
(default `data/daly`) and writes derived files and reports under `BCMI_WORK` (default `work/bcmi`); the released
data are never modified. The FACED notebooks find their inputs through `FACED_INPUT` and write to `FACED_WORKING`
(see the first cell of each notebook).

The `bcmi` extra lists, next to each package, the version used for the results of the thesis; braindecode is pinned
to 1.8.1 because the foundation models are loaded through its classes. The BCMI analyses also need R with `lme4`,
`lmerTest` and `jsonlite` (lme4 2.0.6 and lmerTest 3.2.1 were used), the `transcription` extra in a separate
environment with the checkpoint of the piano transcription model of Kong et al., and, only to listen to the music
proposed by the inversion, FluidSynth (2.6.1) with the YDP grand piano soundfont.

</details>

<details>
<summary><b>Reproducing the FACED benchmark</b></summary>
<br>

```bash
python scripts/faced/pack_faced.py --src <Processed_data> --out data/faced
python scripts/faced/fetch_cbramod_weights.py --out data/weights
```

The three training notebooks ran on Kaggle with two T4 GPUs; each session stops before the time limit and resumes
from the results attached as input. The analysis notebook needs no GPU. The configurations selected by the
hyperparameter searches are stored in `src/crossstim/faced/hpo_best`, so the training notebooks can run without
repeating the searches.

| Notebook | Thesis |
|---|---|
| `01_benchmark.ipynb` | hyperparameter search and reproduction of the foundation models (Sections 5.5-5.6); shared clips, unseen clips, ladder of protocols, window length, pretraining and alignment (Sections 6.2.1-6.2.5) |
| `02_stimulus_controls.ipynb` | permuted labels, size-matched protocol, clip-identity probe, band and channel ablations (Sections 6.2.3-6.2.4), checks of Section 6.3 |
| `03_valence_self_reports.ipynb` | binary valence and self-reports as labels (Sections 6.2.6-6.2.7) |
| `04_analysis.ipynb` | every FACED table, test and figure of Chapters 5 and 6 |

</details>

<details>
<summary><b>Reproducing the affective BCMI</b></summary>
<br>

The steps are numbered in the order in which they must run; each script documents its commands at the top. The
held-out pieces are fixed in `configs/bcmi` and are read only by the final tests (the held-out test of the
classifiers and the test of the final encoding models).

| Step | Script | Thesis |
|---|---|---|
| 1 | `01_cache.py`: 100 Hz cache and canonical segments | Section 5.1.1 |
| 2 | `02_audio_identity.py`: distinct recordings among the stimuli, sessions | Table 5.1 |
| 3 | `03_preprocess.py`: ICA with ICLabel, band powers, 27-channel variant | Section 5.2.2 |
| 4 | `04_music_parameters.py`: transcription and measured musical parameters | Sections 4.4, 5.4 |
| 5 | `05_labels.py`: delay of the report and labels of the rating | Section 5.2.2 |
| 6 | `06_trials.py`: EEG indices, features and controls per segment | Section 5.2.2 |
| 7 | `07_rating_decoding.py`: rating explained by the music and the EEG | Table 6.1 |
| 8 | `08_indices.py`: indices of the literature, battery and reliability | Section 6.1.2 |
| 9 | `09_physiology.py`: heart rate and skin conductance | Section 6.1.2 |
| 10 | `10_hand.py`: continuous rating with and without the movement of the cursor | Table 6.2 |
| 11 | `11_arousal_checks.py`: calibrated battery of the arousal decoder | Section 6.1.2 |
| 12 | `12_classifiers.py`: battery of the classifiers, nested cross-validation, held-out test | Figure 6.1, Section 6.1.3 |
| 13 | `13_positive_control.py`: temporal response functions, identification of the pieces | Section 6.1.1 |
| 14 | `14_replication.py`: replication of Daly et al. and models of the music alone | Section 6.1.2 |
| 15 | `15_inversion.py`: mixed models, TPE search, MAP-Elites, rendering | Table 6.4 |
| 16 | `16_figures.py`: figures of the case study | Figure 5.1, Figure 6.1 |
| 17 | `17_encoding_inputs.py`: windows, tokens of REVE, LaBraM and CBraMod, slow EEG, music features | Section 5.4 |
| 18 | `18_encoding.py`: ceiling, final encoding models, comparison of the representations | Section 6.1.4, Table 6.3 |

Steps 17 and 18 need a CUDA GPU (an RTX 5090 with 32 GB was used), the inversion needs R, and the other steps run
on the CPU. Every random generator is seeded, and neural networks run with deterministic algorithms and without
TF32.

</details>

## Citation

```bibtex
@mastersthesis{daprile2026beyond,
  author = {D'Aprile, Francesco},
  title  = {Beyond Seen Stimuli: Cross-Stimulus Generalization of EEG Emotion Decoders and Foundation Models},
  school = {Sapienza University of Rome},
  year   = {2026}
}
```

Advisor: Danilo Avola. Co-advisor: Maurizio Mancini.

## License

The code of this repository is released under the MIT license (`LICENSE`). The third-party code it includes keeps
the license of its authors:

- `src/crossstim/faced/models/cbramod`: model code of CBraMod (Wang et al.), MIT license, file `LICENSE` in the
  folder; the only change is the relative import.
- `src/crossstim/faced/models/reve`: model code of REVE (El Ouahidi et al.), MIT license, file `LICENSE` in the
  folder. The REVE weights are distributed by their authors under the REVE Responsible Use License and must be
  downloaded from their repository after accepting it.
- MERT-v1-95M is released under CC BY-NC 4.0; its code is imported from the downloaded files.
