"""Signal processing and per-window feature extraction.

Design: each signal is filtered ONCE over the whole recording (filters need context),
events (heart beats, breaths, skin-conductance responses) are detected once, and then
each window just summarises the samples / events that fall inside it.
The same functions are used for WESAD-wrist and PhysioNet-wrist, so the two feature
sets are directly comparable (same Empatica E4 device and sampling rates).
"""
import numpy as np
from scipy import signal as sps

# ---------------------------------------------------------------- filters

def _sos(kind, cutoff, fs, order=3):
    return sps.butter(order, cutoff, btype=kind, fs=fs, output="sos")

def bandpass(x, fs, lo, hi, order=3):
    return sps.sosfiltfilt(_sos("bandpass", [lo, hi], fs, order), x)

def lowpass(x, fs, hi, order=3):
    return sps.sosfiltfilt(_sos("lowpass", hi, fs, order), x)

def resample(x, fs_in, fs_out):
    """Polyphase resampling (with anti-alias filtering), e.g. chest 700 Hz -> 4 Hz."""
    from math import gcd
    g = gcd(int(fs_in), int(fs_out))
    return sps.resample_poly(x, int(fs_out) // g, int(fs_in) // g)

# ---------------------------------------------------------------- preprocessing (whole recording)

def prep_heart(x, fs, kind):
    """Return beat times (s). kind = 'bvp' (wrist PPG) or 'ecg' (chest)."""
    x = np.asarray(x, float).ravel()
    if kind == "bvp":
        f = bandpass(x, fs, 0.7, 3.5)
        peaks, _ = sps.find_peaks(f, distance=int(0.33 * fs), height=0)
    else:
        f = bandpass(x, fs, 5, 15)
        # make R-peaks point upward
        if abs(np.percentile(f, 0.5)) > abs(np.percentile(f, 99.5)):
            f = -f
        thr = 0.35 * np.percentile(f, 99.5)
        peaks, _ = sps.find_peaks(f, distance=int(0.33 * fs), height=thr)
    return peaks / fs


def prep_eda(x, fs):
    """Return dict with cleaned EDA, tonic, phasic (all at fs) and SCR peak times/amplitudes."""
    x = np.asarray(x, float).ravel()
    clean = lowpass(x, fs, min(1.0, 0.45 * fs))
    tonic = lowpass(clean, fs, 0.05, order=2)
    phasic = clean - tonic
    pk, props = sps.find_peaks(phasic, prominence=0.01, distance=max(1, int(1.0 * fs)))
    return {"fs": fs, "clean": clean, "tonic": tonic, "phasic": phasic,
            "scr_t": pk / fs, "scr_amp": props["prominences"]}


def prep_resp(x, fs_in, fs=10):
    x = resample(np.asarray(x, float).ravel(), fs_in, fs)
    f = bandpass(x, fs, 0.1, 0.7, order=2)
    pk, props = sps.find_peaks(f, distance=int(1.5 * fs), prominence=0.3 * np.std(f))
    return {"fs": fs, "sig": f, "breath_t": pk / fs, "amp": props["prominences"]}

# ---------------------------------------------------------------- window features

def _slope(y, fs):
    if len(y) < 2:
        return np.nan
    t = np.arange(len(y)) / fs
    return np.polyfit(t, y, 1)[0]


def hrv_feats(beat_t, t0, t1, p):
    b = beat_t[(beat_t >= t0) & (beat_t < t1)]
    ibi = np.diff(b)
    ibi = ibi[(ibi > 0.3) & (ibi < 2.0)]
    if len(ibi) > 3:  # drop beats that deviate >30 % from the window median (missed/extra beats)
        ibi = ibi[np.abs(ibi - np.median(ibi)) < 0.3 * np.median(ibi)]
    keys = ["hr_mean", "hr_std", "ibi_mean", "sdnn", "rmssd", "pnn50"]
    if len(ibi) < 5:
        return {f"{p}_{k}": np.nan for k in keys}
    hr = 60 / ibi
    d = np.diff(ibi)
    return {f"{p}_hr_mean": hr.mean(), f"{p}_hr_std": hr.std(),
            f"{p}_ibi_mean": ibi.mean(), f"{p}_sdnn": ibi.std(),
            f"{p}_rmssd": np.sqrt(np.mean(d ** 2)), f"{p}_pnn50": np.mean(np.abs(d) > 0.05)}


def eda_feats(e, t0, t1, p):
    fs = e["fs"]
    i0, i1 = int(t0 * fs), int(t1 * fs)
    c, ph, to = e["clean"][i0:i1], e["phasic"][i0:i1], e["tonic"][i0:i1]
    m = (e["scr_t"] >= t0) & (e["scr_t"] < t1)
    minutes = (t1 - t0) / 60
    return {f"{p}_eda_mean": c.mean(), f"{p}_eda_std": c.std(), f"{p}_eda_min": c.min(),
            f"{p}_eda_max": c.max(), f"{p}_eda_range": c.max() - c.min(),
            f"{p}_eda_slope": _slope(c, fs), f"{p}_eda_tonic_mean": to.mean(),
            f"{p}_eda_phasic_std": ph.std(), f"{p}_scr_rate": m.sum() / minutes,
            f"{p}_scr_amp_mean": e["scr_amp"][m].mean() if m.any() else 0.0}


def temp_feats(x, fs, t0, t1, p):
    w = x[int(t0 * fs):int(t1 * fs)]
    return {f"{p}_temp_mean": w.mean(), f"{p}_temp_std": w.std(), f"{p}_temp_min": w.min(),
            f"{p}_temp_max": w.max(), f"{p}_temp_slope": _slope(w, fs)}


def acc_feats(xyz, fs, t0, t1, p):
    w = xyz[int(t0 * fs):int(t1 * fs)]
    mag = np.linalg.norm(w, axis=1)
    return {f"{p}_acc_mag_mean": mag.mean(), f"{p}_acc_mag_std": mag.std(),
            f"{p}_acc_x_std": w[:, 0].std(), f"{p}_acc_y_std": w[:, 1].std(),
            f"{p}_acc_z_std": w[:, 2].std()}


def resp_feats(r, t0, t1, p):
    fs = r["fs"]
    seg = r["sig"][int(t0 * fs):int(t1 * fs)]
    m = (r["breath_t"] >= t0) & (r["breath_t"] < t1)
    bi = np.diff(r["breath_t"][m])
    return {f"{p}_resp_rate": 60 / bi.mean() if len(bi) >= 2 else np.nan,
            f"{p}_resp_interval_std": bi.std() if len(bi) >= 2 else np.nan,
            f"{p}_resp_amp_mean": r["amp"][m].mean() if m.any() else np.nan,
            f"{p}_resp_std": seg.std()}

# ---------------------------------------------------------------- wrist (E4) – shared by both datasets

def prep_wrist(bvp, eda, temp, acc_raw_64ths):
    """Inputs at native E4 rates (BVP 64, EDA 4, TEMP 4, ACC 32 Hz; ACC in 1/64 g)."""
    return {"beats": prep_heart(bvp, 64, "bvp"),
            "eda": prep_eda(eda, 4),
            "temp": np.asarray(temp, float).ravel(),
            "acc": np.asarray(acc_raw_64ths, float) / 64.0}


def wrist_window(w, t0, t1):
    f = {}
    f.update(hrv_feats(w["beats"], t0, t1, "wrist"))
    f.update(eda_feats(w["eda"], t0, t1, "wrist"))
    f.update(temp_feats(w["temp"], 4, t0, t1, "wrist"))
    f.update(acc_feats(w["acc"], 32, t0, t1, "wrist"))
    return f


def window_starts(duration_s, win, step):
    return np.arange(0, duration_s - win + 1e-9, step)
