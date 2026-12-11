"""Create SMALL FAKE datasets in the exact WESAD / PhysioNet file formats, so the whole
pipeline can be smoke-tested without the real data:  python tests/make_synthetic.py OUTDIR
Numbers produced from this are meaningless - only use it to check the code runs."""
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def beats(dur, hr_fn):
    t, out = 0.0, []
    while t < dur:
        hr = hr_fn(t) + rng.normal(0, 2)
        t += 60 / hr; out.append(t)
    return np.array(out)


def pulse_train(bt, fs, dur, width):
    t = np.arange(int(dur * fs)) / fs
    x = np.zeros_like(t)
    for b in bt:
        i = int(b * fs)
        lo, hi = max(0, i - 4 * int(width * fs)), min(len(t), i + 4 * int(width * fs))
        x[lo:hi] += np.exp(-0.5 * ((t[lo:hi] - b) / width) ** 2)
    return x


def eda(dur, fs, stress_fn):
    t = np.arange(int(dur * fs)) / fs
    x = 2 + 1.5 * np.array([stress_fn(v) for v in t]) + 0.05 * np.sin(t / 60)
    for s in rng.uniform(0, dur, int(dur / 20)):
        x += 0.15 * (1 + stress_fn(s)) * np.exp(-np.clip(t - s, 0, None) / 3) * (t > s)
    return x + rng.normal(0, 0.005, len(t))


def wesad_subject(sid, out):
    plan = [(0, 60), (1, 600), (0, 60), (3, 240), (0, 60), (2, 420), (0, 60)]
    lab = np.concatenate([np.full(d * 700, l) for l, d in plan])
    dur = len(lab) / 700
    s_fn = lambda t: float(lab[min(int(t * 700), len(lab) - 1)] == 2)
    hr = lambda t: 68 + 18 * s_fn(t) + rng.normal(0, 0) + int(sid[1:]) % 5
    bt = beats(dur, hr)
    br = beats(dur, lambda t: 14 + 6 * s_fn(t))
    t700 = np.arange(len(lab)) / 700
    chest = {"ECG": (pulse_train(bt, 700, dur, 0.01) + rng.normal(0, 0.03, len(lab)))[:, None],
             "EDA": np.interp(t700, np.arange(int(dur * 4)) / 4, eda(dur, 4, s_fn))[:, None],
             "Temp": (34 - 0.5 * np.array([s_fn(v) for v in t700[::700]]).repeat(700)[:len(lab)]
                      + rng.normal(0, 0.01, len(lab)))[:, None],
             "Resp": np.interp(t700, br, np.tile([1.0, -1.0], len(br))[:len(br)])[:, None],
             "ACC": rng.normal(0, 0.02, (len(lab), 3)) + [0, 0, 1],
             "EMG": rng.normal(0, 0.01, (len(lab), 1))}
    wrist = {"BVP": (pulse_train(bt + 0.2, 64, dur, 0.12) + rng.normal(0, 0.05, int(dur * 64)))[:, None],
             "EDA": eda(dur, 4, s_fn)[:, None] * 0.5,
             "TEMP": (32 - 0.7 * np.array([s_fn(v) for v in np.arange(int(dur * 4)) / 4])
                      + rng.normal(0, 0.02, int(dur * 4)))[:, None],
             "ACC": rng.normal(0, 2, (int(dur * 32), 3)) + [0, 0, 64]}
    (out / sid).mkdir(parents=True, exist_ok=True)
    with open(out / sid / f"{sid}.pkl", "wb") as fh:
        pickle.dump({"signal": {"chest": chest, "wrist": wrist}, "label": lab, "subject": sid}, fh)


def e4_csv(path, start, fs, x):
    x = np.atleast_2d(x.T).T
    head = pd.DataFrame([[start] * x.shape[1], [fs] * x.shape[1]])
    pd.concat([head, pd.DataFrame(x)]).to_csv(path, header=False, index=False)


def physio_session(sid, phases, out):
    """phases: list of (name, minutes, is_stress); a tag is written at every phase boundary."""
    pre = 120.0
    bounds = np.cumsum([pre] + [m * 60 for _, m, _ in phases])
    dur = bounds[-1] + 60
    def s_fn(t):
        for (n, m, s), a, b in zip(phases, bounds[:-1], bounds[1:]):
            if a <= t < b:
                return float(s)
        return 0.0
    start = pd.Timestamp("2013-02-20 17:55:19")
    bt = beats(dur, lambda t: 72 + 15 * s_fn(t))
    d = out / sid; d.mkdir(parents=True, exist_ok=True)
    e4_csv(d / "BVP.csv", str(start), 64.0, pulse_train(bt, 64, dur, 0.12) + rng.normal(0, 0.05, int(dur * 64)))
    e4_csv(d / "EDA.csv", str(start), 4.0, eda(dur, 4, s_fn) * 0.5)
    e4_csv(d / "TEMP.csv", str(start + pd.Timedelta(seconds=1)), 4.0,
           32 - 0.7 * np.array([s_fn(v) for v in np.arange(int(dur * 4)) / 4]))
    e4_csv(d / "ACC.csv", str(start), 32.0, rng.normal(0, 2, (int(dur * 32), 3)) + [0, 0, 64])
    tags = [str(start + pd.Timedelta(seconds=float(b))) for b in bounds]
    pd.DataFrame(tags).to_csv(d / "tags.csv", header=False, index=False)


# Same phase order and tag layout as the real sessions (see stressdet/physionet.py).
V1 = [("baseline", 3, 0), ("leadin", 1.8, 0), ("stroop", 2, 1), ("rest1", 6, 0), ("tmct", 2.2, 1),
      ("rest2", 5, 0), ("real", 0.5, 1), ("gap", 0.6, 0), ("opposite", 0.5, 1), ("gap", 0.5, 0),
      ("subtract", 0.5, 1), ("after", 0.5, 0)]
V2 = [("baseline", 2, 0), ("tmct", 4.2, 1), ("rest1", 14, 0), ("real", 0.7, 1), ("gap", 0.4, 0),
      ("opposite", 0.7, 1), ("rest2", 13, 0), ("subtract", 0.7, 1)]

if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
    for sid in ["S2", "S3", "S4", "S5", "S6"]:
        wesad_subject(sid, root / "WESAD"); print("wrote", sid)
    st = root / "physionet" / "Wearable_Dataset" / "STRESS"
    for sid in ["S01", "S03", "S04"]:
        physio_session(sid, V1, st)
    for sid in ["f01", "f02", "f03"]:
        physio_session(sid, V2, st)
    physio_session("f09", V2[:5], st)  # odd number of tags -> needs_review
    print("wrote PhysioNet sessions to", st)
