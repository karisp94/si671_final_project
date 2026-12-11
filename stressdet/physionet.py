"""PhysioNet 'Wearable Device Dataset from Induced Stress and Structured Exercise Sessions'
(Hongn et al. 2025) -> per-window wrist feature table (processed/physionet_features.csv).

Phase labelling
---------------
The phases are marked with E4 button presses (tags.csv). t0, t1, ... below are the rows of
tags.csv. The stress spans follow the dataset's own notebook (Wearable_Dataset.ipynb, function
graph_multiple). That notebook puts the session start in front of the tags, so its tag i is t(i-1)
here. The rest and baseline spans are the gaps between them; their lengths match the protocol
in every session (baseline ~3 min, rests ~6/5 min in V1 and ~14/13 min in V2):

  V1 (Sxx, 13 tags): baseline t0-t1, Stroop t2-t3, rest1 t3-t4, TMCT t4-t5, rest2 t5-t6,
                     real opinion t6-t7, opposite opinion t8-t9, subtraction t10-t11
                     (t1-t2 is the lead-in to the Stroop test and is not used)
  V2 (fxx,  9 tags): baseline t0-t1, TMCT t1-t2, rest1 t2-t3, real opinion t3-t4,
                     opposite opinion t5-t6, rest2 t6-t7, subtraction t7-t8

A phase can have several rows (e.g. the three 30 s V1 tasks are all 'tasks').
Sessions with a different number of tags are marked 'needs_review' and skipped.
Check with `python run.py inspect-physionet` (plots each session with its tags). Fix any row by
editing processed/physionet_segments.csv; your edits are kept on re-runs.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from . import config as C
from . import signals as S

PHASE_MAP = {
    ("V1", 13): [("baseline", 0, 1), ("stroop", 2, 3), ("rest1", 3, 4), ("tmct", 4, 5),
                 ("rest2", 5, 6), ("tasks", 6, 7), ("tasks", 8, 9), ("tasks", 10, 11)],
    ("V2", 9): [("baseline", 0, 1), ("tmct", 1, 2), ("rest1", 2, 3), ("opinion", 3, 4),
                ("opinion", 5, 6), ("rest2", 6, 7), ("subtract", 7, 8)],
}
STRESS_PHASES = {"stroop", "tmct", "tasks", "opinion", "subtract"}
NONSTRESS_PHASES = {"baseline", "rest1", "rest2"}
REST_SECOND_HALF = True   # use only the 2nd half of rests (lets the body recover from the task)


def stress_dir(root=C.PHYSIONET_DIR):
    root = Path(root)
    for cand in [root / "Wearable_Dataset" / "STRESS", root / "STRESS", root]:
        if cand.is_dir() and any(cand.glob("*/EDA.csv")):
            return cand
    raise SystemExit(f"Could not find the STRESS folder under {root}")


def _parse_time(v):
    try:
        return pd.to_datetime(float(v), unit="s")      # raw Empatica export (unix time)
    except (TypeError, ValueError):
        return pd.to_datetime(v)                        # PhysioNet export (datetime string)


def read_e4(path):
    raw = pd.read_csv(path, header=None)
    start, fs = _parse_time(raw.iloc[0, 0]), float(raw.iloc[1, 0])
    return start, fs, raw.iloc[2:].astype(float).to_numpy()


def read_tags(path):
    try:
        t = pd.read_csv(path, header=None)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return []
    return [_parse_time(v) for v in t.iloc[:, 0]]


def load_session(folder):
    """Load and align one session. Returns signals trimmed to a common start + tag times (s)."""
    sig = {k: read_e4(folder / f"{k}.csv") for k in ["BVP", "EDA", "TEMP", "ACC"]}
    t_ref = max(s[0] for s in sig.values())
    out = {}
    for k, (start, fs, x) in sig.items():
        drop = int(round((t_ref - start).total_seconds() * fs))
        out[k] = x[drop:]
    dur = min(len(out[k]) / C.FS_WRIST[k] for k in out)
    tags = [(t - t_ref).total_seconds() for t in read_tags(folder / "tags.csv")]
    return out, tags, dur, t_ref


def version_of(sid):
    return "V1" if sid.upper().startswith("S") else "V2"


def default_segments(sid, tags):
    v = version_of(sid)
    rule = PHASE_MAP.get((v, len(tags)))
    if rule is None:
        return [dict(subject=sid, version=v, phase="", start_s=np.nan, end_s=np.nan,
                     n_tags=len(tags), status="needs_review")]
    return [dict(subject=sid, version=v, phase=ph, start_s=tags[a], end_s=tags[b],
                 n_tags=len(tags), status="auto") for ph, a, b in rule]


def sessions(root):
    sd = stress_dir(root)
    return sorted([p for p in sd.iterdir() if p.is_dir() and (p / "EDA.csv").exists()])


def inspect(root=C.PHYSIONET_DIR, force=False, plots=True):
    """Write processed/physionet_segments.csv (if absent) and one tag plot per session."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seg_path = C.PROCESSED_DIR / "physionet_segments.csv"
    seg_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = C.FIG_DIR / "physionet_tags"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for folder in sessions(root):
        sid = folder.name
        sig, tags, dur, _ = load_session(folder)
        gaps = np.diff(tags)
        summary.append({"subject": sid, "n_tags": len(tags), "duration_min": dur / 60,
                        "gaps_min": " ".join(f"{g / 60:.1f}" for g in gaps)})
        segs = default_segments(sid, tags)
        rows += segs
        if plots:
            eda = np.ravel(sig["EDA"]); t = np.arange(len(eda)) / 4
            fig, ax = plt.subplots(figsize=(12, 3))
            ax.plot(t / 60, eda, lw=0.8, color="#2a6f97")
            for i, tg in enumerate(tags):
                ax.axvline(tg / 60, color="k", lw=0.6, ls="--")
                ax.text(tg / 60, ax.get_ylim()[1], f"t{i}", fontsize=7, va="bottom", ha="center")
            for s in segs:
                if s["status"] == "auto":
                    col = "#e76f51" if s["phase"] in STRESS_PHASES else "#90be6d"
                    ax.axvspan(s["start_s"] / 60, s["end_s"] / 60, color=col, alpha=0.25)
                    ax.text((s["start_s"] + s["end_s"]) / 120, ax.get_ylim()[0], s["phase"],
                            fontsize=7, ha="center", va="bottom")
            ax.set(xlabel="minutes", ylabel="EDA (µS)",
                   title=f"{sid}  ({len(tags)} tags; red = stress, green = non-stress)")
            fig.tight_layout(); fig.savefig(fig_dir / f"{sid}.png", dpi=110); plt.close(fig)
    pd.DataFrame(summary).to_csv(C.PROCESSED_DIR / "physionet_tag_summary.csv", index=False)
    if seg_path.exists() and not force:
        print(f"Kept your existing {seg_path} (use --force to regenerate)")
    else:
        pd.DataFrame(rows).to_csv(seg_path, index=False)
        print(f"Wrote {seg_path}")
    s = pd.DataFrame(summary)
    print(s.to_string(index=False))
    print(f"\nPlots: {fig_dir}")
    return pd.read_csv(seg_path)


def build(root=C.PHYSIONET_DIR, win=C.WINDOW_SEC, step=C.STEP_SEC):
    seg_path = C.PROCESSED_DIR / "physionet_segments.csv"
    segs = pd.read_csv(seg_path) if seg_path.exists() else inspect(root, plots=False)
    segs = segs[(segs.status != "needs_review") & segs.phase.notna() & (segs.phase != "")]
    frames = []
    for folder in sessions(root):
        sid = folder.name
        subj = sid.split("_")[0]
        if subj in C.PHYSIONET_EXCLUDE or sid in C.PHYSIONET_EXCLUDE:
            print(f"  [skip] {sid} (known data problem)"); continue
        ss = segs[segs.subject == sid]
        if ss.empty:
            print(f"  [skip] {sid} (no usable segments - see physionet_segments.csv)"); continue
        sig, _, dur, _ = load_session(folder)
        w = S.prep_wrist(sig["BVP"], sig["EDA"], sig["TEMP"], sig["ACC"])
        rows = []
        for _, s in ss.iterrows():
            a, b = float(s.start_s), min(float(s.end_s), dur)
            if s.phase.startswith("rest") and REST_SECOND_HALF:
                a = (a + b) / 2
            if s.phase in STRESS_PHASES:
                y = 1
            elif s.phase in NONSTRESS_PHASES:
                y = 0
            else:
                continue
            for t0 in a + S.window_starts(b - a, win, step):
                r = {"subject": subj, "session": sid, "version": s.version, "t_start": t0,
                     "phase": s.phase, "stress": y}
                r.update(S.wrist_window(w, t0, t0 + win))
                rows.append(r)
        df = pd.DataFrame(rows)
        print(f"  PhysioNet {sid}: {len(df)} windows " +
              (str(df.phase.value_counts().to_dict()) if len(df) else ""))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    out = C.PROCESSED_DIR / "physionet_features.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}  ({len(df)} windows, {df.subject.nunique()} subjects, "
          f"{df.stress.mean():.0%} stress)")
    return df
