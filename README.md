# How much stress information does a wrist wearable capture?

SI 671 final project. Compares wrist-only (Empatica E4), chest-only (RespiBAN) and combined
physiological features for detecting stress in **WESAD**, then tests the wrist models on a
second study, the **PhysioNet wearable stress dataset** (Hongn et al., 2025), which uses the same E4.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data

The raw data is not included in this repository. Download both datasets and unzip them into `data/`:

| Dataset | Size | Source | Expected location |
|---|---|---|---|
| WESAD | ~2.5 GB | [UCI Machine Learning Repository](https://doi.org/10.24432/C57K5T) | `data/WESAD/S2/S2.pkl` … `data/WESAD/S17/S17.pkl` |
| PhysioNet wearable stress dataset (v1.0.1) | ~250 MB | [PhysioNet](https://physionet.org/content/wearable-device-dataset/1.0.1/) → "Download the ZIP file" | `data/wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1/Wearable_Dataset/STRESS/S01/…` |

**Alternative download:** both datasets, already arranged in the folder structure above, are also available on [Google Drive](https://drive.google.com/drive/folders/1uuRzHwpFWy8OpcO1_W14VyhyZy6upUwu?usp=drive_link). Download the folder and place it in the repository as `data/`.

**Using a different location:** if you keep the data somewhere else, pass the paths on the command line:

    python run.py all --wesad /path/to/WESAD --physionet /path/to/physionet

## 3. Run

```bash
python run.py wesad              # ~1-2 min per subject -> processed/wesad_features.csv
python run.py inspect-physionet  # plots every session with its tags -> CHECK THESE (see §4)
python run.py physionet          # -> processed/physionet_features.csv
python run.py analyze            # objective 1 -> results/, results/figures/
python run.py model              # objective 2 -> results/, results/summary.md
```

`python run.py all` runs everything in order. To check the code without the real data:
`python tests/make_synthetic.py synth && python run.py all --wesad synth/WESAD --physionet synth/physionet`
(fake data, so the scores are meaningless).

## 4. ⚠ Check the PhysioNet phase labels

PhysioNet marks protocol phases with E4 button presses (`tags.csv`). `stressdet/physionet.py` maps them by
tag count (V1 = 13 tags, V2 = 9 tags). The stress spans follow the dataset's own notebook
(`Wearable_Dataset.ipynb`, function `graph_multiple`; note that it puts the session start in front of the tags,
so its tag *i* is row *i−1* of `tags.csv`). The baseline and rest spans are the gaps between them.
Sessions with any other tag count are marked `needs_review` and skipped.

1. Open `results/figures/physionet_tags/*.png`. Each shows EDA with the tags and the phases
   assigned to them: stress phases are red and should line up with EDA rises.
2. Fix wrong or `needs_review` rows by editing `processed/physionet_segments.csv`
   (`start_s`/`end_s` are seconds from the session start; phase names: `baseline`, `rest1`,
   `rest2`, `stroop`, `tmct`, `tasks`, `opinion`, `subtract`; set `status` to `manual`).
   Then re-run `python run.py physionet` and `python run.py model`. Your edits are kept unless you pass `--force`.

## 5. Methods

* **Windows:** 60 s, step 30 s. A window is kept only if it lies entirely inside one condition.
* **WESAD labels:** baseline (1), stress/TSST (2), amusement (3). Binary target: stress vs. non-stress (baseline + amusement).
* **PhysioNet labels:** stress = Stroop, TMCT and the speaking/math tasks (real opinion, opposite opinion, subtraction). Non-stress = baseline and the
  2nd half of each rest period. The 30 s tasks are shorter than one window, so stress windows
  come mostly from the TMCT and Stroop.
* **Features**, extracted the same way for both datasets' wrist data. Each signal is filtered over the whole recording, then summarised per window:
  * Heart: beat detection on BVP (0.7–3.5 Hz) or ECG (5–15 Hz), giving HR mean/SD, IBI mean, SDNN, RMSSD and pNN50
  * EDA: 1 Hz low-pass, then tonic (<0.05 Hz) and phasic components; mean/SD/min/max/range/slope, tonic mean, phasic SD, SCR rate and mean SCR amplitude
  * Temperature: mean/SD/min/max/slope
  * Acceleration: magnitude mean/SD and per-axis SD (wrist converted from 1/64 g to g)
  * Respiration (chest only): breathing rate, breath-interval SD, amplitude, signal SD
* **Normalisation:** each feature is z-scored within each subject (`subject_z`), like a wearable calibrated to its user.
  Two alternatives are reported alongside: `rest_z` and `raw` (no per-subject scaling).
  `rest_z` z-scores each subject against a calibration period only, like a device calibrated on a known rest period. The
  calibration period is the first half of the baseline in WESAD, and baseline + `rest1` in PhysioNet
  (`common.calibration_split`). It is chosen by protocol phase, not by stress label, and its windows are **never scored**.
  WESAD baseline windows that overlap it in time are not scored either. All three normalisations are scored on the same windows.
* **Permutation test:** stress labels shuffled within each subject and the whole LOSO rerun 200 times (subject_z,
  logistic regression), giving the pipeline's chance-level F1 and a p-value (`results/permutation_test.csv`).
* **Paired comparison:** Wilcoxon signed-rank test on per-subject macro-F1 for wrist vs chest vs combined
  (`results/paired_tests.csv`, per-subject scores in `results/per_subject_scores.csv`).
* **Per-phase external results:** share of PhysioNet windows predicted "stress" in each scored phase, i.e. the detection
  rate for Stroop/TMCT and the false-alarm rate for `rest2` (`results/external_by_phase.csv`). Baseline and `rest1` are
  calibration windows and are not scored.
* **Feature importance:**
  * Mutual information
  * Random-forest permutation importance on held-out subjects
  * Modality-level permutation importance (all features of one sensor shuffled together, which handles correlated features)
  * Per-subject Cohen's d, stress vs. baseline
* **Models:** logistic regression (standardised, class-balanced) and random forest (300 trees, class-balanced).
* **Evaluation:** leave-one-subject-out CV, reporting accuracy, macro-F1 and stress-class F1.
  Imputation, scaling and top-k feature selection (mutual information) are all fit *inside* each training fold, so the
  held-out subject never influences them. This also applies to the permutation importances in `analysis.py`.
* **External test:** train on all WESAD wrist windows, test on every PhysioNet subject. A PhysioNet-internal LOSO is reported as a reference ceiling.

## 6. Outputs

| File | What |
|---|---|
| `processed/wesad_features.csv`, `processed/physionet_features.csv` | feature datasets (subject, condition/phase, label, features) |
| `results/summary.md` | all headline numbers in one place |
| `results/model_comparison.csv`, `figures/fig_model_comparison.png`, `figures/confusion_matrices.png` | wrist vs chest vs combined |
| `results/feature_importance.csv`, `results/modality_importance.csv`, `figures/fig_importance.png`, `figures/fig_modality_importance.png` | which measurements matter |
| `results/subject_consistency.csv`, `figures/fig_subject_consistency.png` | do the patterns hold across people? |
| `figures/fig_boxplots_top_features.png`, `figures/fig_correlation.png`, `results/condition_means.csv` | exploratory analysis |
| `results/topk_wrist.csv`, `results/topk_selected_features.csv`, `figures/fig_topk_wrist.png` | small wrist feature sets |
| `results/external_physionet.csv`, `figures/fig_external.png` | generalisation to PhysioNet |
| `results/external_by_phase.csv` | PhysioNet detection / false-alarm rate per protocol phase |
| `results/paired_tests.csv`, `results/per_subject_scores.csv` | wrist vs chest vs combined, tested per subject |
| `results/permutation_test.csv` | chance-level F1 of the pipeline and p-value |
| `results/response_size.csv`, `figures/fig_response_size.png` | size of the stress response in each dataset (raw units and rest-SD units) |

## 7. Known limitations

* Both datasets are small: 15 and ~34 participants, mostly young adults in a lab setting.
* Excluded PhysioNet sessions: S02 (duplicated samples) and f07 (PPG/temperature sensor covered).
  f14's recording is split in two: `f14_a` has no tags and is skipped. `f14_b` has the usual 9 tags and is used
  as normal. Its t0–t1 span looks like a baseline, although `data_constraints.txt` says the baseline is in `f14_a`.
* The stressors differ: TSST (public speaking + math) in WESAD vs. Stroop/TMCT (cognitive + noise) in PhysioNet.
* Subject-wise normalisation (`subject_z`) uses each person's own mix of stress and non-stress windows (no labels).
  A real device would calibrate on rest data only; `rest_z` does that, but it assumes the device knows when the person was
  asked to rest.
* Simple peak detectors are used (no neurokit), so wrist BVP beats can be missed during movement.
  
## References

Schmidt et al., *Introducing WESAD*, ICMI 2018. · Hongn, Bosch, Prado & Bonomini (2025),
Wearable Device Dataset from Induced Stress and Structured Exercise Sessions (v1.0.1), PhysioNet,
https://doi.org/10.13026/he0v-tf17 · Hongn et al. (2025), *Scientific Data* 12, https://doi.org/10.1038/s41597-025-04845-9
