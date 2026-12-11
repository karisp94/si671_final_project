"""WESAD -> per-window feature table (processed/wesad_features.csv)."""
import pickle
import numpy as np
import pandas as pd

from . import config as C
from . import signals as S


def load_subject(wesad_dir, sid):
    with open(wesad_dir / sid / f"{sid}.pkl", "rb") as fh:
        return pickle.load(fh, encoding="latin1")


def prep_chest(ch):
    fs = C.FS_CHEST
    return {"beats": S.prep_heart(ch["ECG"], fs, "ecg"),
            "eda": S.prep_eda(S.resample(np.ravel(ch["EDA"]), fs, 4), 4),
            "temp": S.resample(np.ravel(ch["Temp"]), fs, 4),
            # chest ACC is already in g; resample each axis to 32 Hz like the wrist
            "acc": np.column_stack([S.resample(np.asarray(ch["ACC"], float)[:, k], fs, 32)
                                    for k in range(3)]),
            "resp": S.prep_resp(ch["Resp"], fs)}


def chest_window(c, t0, t1):
    f = {}
    f.update(S.hrv_feats(c["beats"], t0, t1, "chest"))
    f.update(S.eda_feats(c["eda"], t0, t1, "chest"))
    f.update(S.temp_feats(c["temp"], 4, t0, t1, "chest"))
    f.update(S.acc_feats(c["acc"], 32, t0, t1, "chest"))
    f.update(S.resp_feats(c["resp"], t0, t1, "chest"))
    return f


def subject_features(d, sid, win=C.WINDOW_SEC, step=C.STEP_SEC):
    labels = np.asarray(d["label"]).ravel()
    wr, ch = d["signal"]["wrist"], d["signal"]["chest"]
    w = S.prep_wrist(wr["BVP"], wr["EDA"], wr["TEMP"], wr["ACC"])
    c = prep_chest(ch)
    dur = min(len(labels) / C.FS_CHEST, len(np.ravel(wr["EDA"])) / 4)
    rows = []
    for t0 in S.window_starts(dur, win, step):
        t1 = t0 + win
        lab = labels[int(t0 * C.FS_CHEST):int(t1 * C.FS_CHEST)]
        # keep only windows that lie entirely inside one condition of interest
        if lab.min() != lab.max() or lab[0] not in C.WESAD_LABELS:
            continue
        r = {"subject": sid, "t_start": t0, "label": int(lab[0]),
             "condition": C.WESAD_LABELS[int(lab[0])], "stress": int(lab[0] == 2)}
        r.update(S.wrist_window(w, t0, t1))
        r.update(chest_window(c, t0, t1))
        rows.append(r)
    return pd.DataFrame(rows)


def build(wesad_dir=C.WESAD_DIR, subjects=C.WESAD_SUBJECTS, out=None):
    out = out or C.PROCESSED_DIR / "wesad_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for sid in subjects:
        p = wesad_dir / sid / f"{sid}.pkl"
        if not p.exists():
            print(f"  [skip] {p} not found")
            continue
        print(f"  WESAD {sid} ...", flush=True)
        df = subject_features(load_subject(wesad_dir, sid), sid)
        print(f"    {len(df)} windows  " + str(df['condition'].value_counts().to_dict()))
        frames.append(df)
    if not frames:
        raise SystemExit(f"No WESAD subjects found under {wesad_dir}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"Saved {out}  ({len(df)} windows, {df.subject.nunique()} subjects)")
    return df
