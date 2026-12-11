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

## References

Schmidt et al., *Introducing WESAD*, ICMI 2018. · Hongn, Bosch, Prado & Bonomini (2025),
Wearable Device Dataset from Induced Stress and Structured Exercise Sessions (v1.0.1), PhysioNet,
https://doi.org/10.13026/he0v-tf17 · Hongn et al. (2025), *Scientific Data* 12, https://doi.org/10.1038/s41597-025-04845-9
