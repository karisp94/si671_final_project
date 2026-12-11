"""Shared helpers: feature groups, per-subject normalisation, model pipelines."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from . import config as C


def feature_cols(df, group):
    """group: 'wrist', 'chest' or 'combined'."""
    if group == "combined":
        return [c for c in df.columns if c.startswith(("wrist_", "chest_"))]
    return [c for c in df.columns if c.startswith(group + "_")]


def drop_bad_cols(df, cols, max_nan=0.3):
    """Drop features that are mostly missing or constant."""
    keep = [c for c in cols if df[c].isna().mean() <= max_nan and df[c].nunique() > 1]
    return keep


def subject_normalize(df, cols, by="subject"):
    """z-score every feature within each subject. Removes between-person differences in
    resting levels (e.g. someone who always has high skin conductance), which is what a
    personal wearable would do after calibration. Uses only that subject's own data, so it
    does not leak labels or other subjects' data into the test fold."""
    out = df.copy()
    g = out.groupby(by)[cols]
    out[cols] = (out[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return out


def rest_normalize(df, cols, ref_mask, by="subject"):
    """z-score every feature within each subject using ONLY that subject's rest windows
    (ref_mask True), then apply it to all of that subject's windows. This is how a real device
    would calibrate: it records a known rest period and measures everything against it. Unlike
    subject_normalize, the share of stress windows does not affect the scaling."""
    out = df.copy()
    ref = out.loc[ref_mask, [by] + cols].groupby(by)[cols]
    mu = ref.mean().reindex(out[by]).to_numpy()
    sd = ref.std().replace(0, np.nan).reindex(out[by]).to_numpy()
    out[cols] = (out[cols].to_numpy() - mu) / sd
    return out


def calibration_split(df, by="subject"):
    """Which windows calibrate rest_z, and which windows may be scored.

    Calibration windows come from the protocol schedule (a period the person was told to rest),
    not from the stress labels, and they are never scored. So a held-out subject's score can't be
    inflated by windows that were centred on themselves.
      WESAD:     first half of the baseline. Baseline windows that overlap it are not scored.
      PhysioNet: baseline + rest1. Scored = everything else (stress phases + rest2).
    Returns (cal_mask, score_mask) as boolean Series aligned with df."""
    if "condition" in df.columns:                                   # WESAD
        base = df["condition"] == "baseline"
        cut = df[base].groupby(by)["t_start"].median()             # midpoint of each baseline
        c = df[by].map(cut)
        cal = base & (df["t_start"] <= c)
        # a window starting at c spans c..c+60 s, so skip later baseline windows that overlap it
        score = ~base | (df["t_start"] >= c + C.WINDOW_SEC)
    else:                                                           # PhysioNet
        cal = df["phase"].isin(["baseline", "rest1"])
        score = ~cal
    return cal, score


def make_model(name):
    if name == "logreg":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))])
    if name == "rf":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                        class_weight="balanced", n_jobs=-1,
                                                        random_state=C.RANDOM_STATE))])
    raise ValueError(name)


MODEL_LABEL = {"logreg": "Logistic regression", "rf": "Random forest"}


def pretty(feat):
    return feat.replace("wrist_", "W: ").replace("chest_", "C: ").replace("_", " ")
