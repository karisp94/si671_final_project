"""Objective 2: wrist vs chest vs combined, top-k wrist features, and external test on PhysioNet.

All WESAD evaluation is leave-one-subject-out (LOSO): train on 14 people, test on the
15th, repeat for everyone. This keeps each participant's windows together (no leakage).

Outputs (results/):
  model_comparison.csv / fig_model_comparison.png
  topk_wrist.csv       / fig_topk_wrist.png
  topk_selected_features.csv  (how often each wrist feature was picked inside the folds)
  external_physionet.csv / fig_external.png
  confusion_matrices.png
  summary.md           (all headline numbers in one place, for the report)
"""
from functools import partial
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline
from scipy.stats import wilcoxon

from . import config as C
from .common import (feature_cols, drop_bad_cols, subject_normalize, rest_normalize,
                     calibration_split, make_model, MODEL_LABEL, pretty)

GROUPS = ["wrist", "chest", "combined"]
MODELS = ["logreg", "rf"]


def _metrics(y, p):
    return {"accuracy": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro"),
            "f1_stress": f1_score(y, p, pos_label=1, zero_division=0)}


def loso(df, cols, model_fn, test_mask=None):
    """Returns per-subject metrics DataFrame and pooled (y_true, y_pred).
    test_mask: optional boolean mask of windows that may be scored (calibration windows are not).
    Training always uses all windows of the other subjects."""
    X, y, g = df[cols].to_numpy(), df["stress"].to_numpy(), df["subject"].to_numpy()
    keep = np.ones(len(df), bool) if test_mask is None else np.asarray(test_mask, bool)
    per, yt, yp = [], [], []
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        te = te[keep[te]]
        if len(te) == 0:
            continue
        m = model_fn().fit(X[tr], y[tr])
        p = m.predict(X[te])
        per.append({"subject": g[te][0], **_metrics(y[te], p)})
        yt.append(y[te]); yp.append(p)
    return pd.DataFrame(per), np.concatenate(yt), np.concatenate(yp)


def _summ(per, yt, yp, **keys):
    pooled = _metrics(yt, yp)
    return {**keys,
            "acc_mean": per.accuracy.mean(), "acc_sd": per.accuracy.std(),
            "f1_mean": per.f1_macro.mean(), "f1_sd": per.f1_macro.std(),
            "f1_stress_mean": per.f1_stress.mean(),
            "pooled_acc": pooled["accuracy"], "pooled_f1": pooled["f1_macro"]}


def topk_model(k, base):
    steps = make_model(base).steps
    sel = ("sel", SelectKBest(partial(mutual_info_classif, random_state=C.RANDOM_STATE), k=k))
    return Pipeline([steps[0], sel] + steps[1:])   # impute -> select -> (scale) -> classifier


def run(wesad=None, physio=None):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    wesad = wesad if wesad is not None else pd.read_csv(C.PROCESSED_DIR / "wesad_features.csv")
    cols = {g: drop_bad_cols(wesad, feature_cols(wesad, g)) for g in GROUPS}
    all_cols = cols["combined"]
    w_norm = subject_normalize(wesad, all_cols)
    w_cal, w_score = calibration_split(wesad)
    w_rest = rest_normalize(wesad, all_cols, w_cal)
    lines = ["# Results summary\n",
             f"WESAD: {wesad.subject.nunique()} subjects, {len(wesad)} windows "
             f"({C.WINDOW_SEC}s, step {C.STEP_SEC}s), {wesad.stress.mean():.1%} stress.\n"]

    # ---------------- Experiment 1: wrist vs chest vs combined
    print("\n[1] Wrist vs chest vs combined (LOSO)")
    rows, preds, per_all = [], {}, []
    for norm, data in [("subject_z", w_norm), ("rest_z", w_rest), ("raw", wesad)]:
        for g in GROUPS:
            for m in MODELS:
                per, yt, yp = loso(data, cols[g], partial(make_model, m), test_mask=w_score)
                per_all.append(per.assign(normalization=norm, features=g, model=m))
                rows.append(_summ(per, yt, yp, normalization=norm, features=g, model=m,
                                  n_features=len(cols[g])))
                if norm == "subject_z":
                    preds[(g, m)] = (yt, yp)
                print(f"  {norm:9s} {g:8s} {m:6s}  acc {rows[-1]['acc_mean']:.3f}  "
                      f"F1 {rows[-1]['f1_mean']:.3f}")
    comp = pd.DataFrame(rows)
    comp.to_csv(C.RESULTS_DIR / "model_comparison.csv", index=False)
    _plot_comparison(comp)
    _plot_confusions(preds)
    lines += ["## 1. Wrist vs chest vs combined (LOSO, mean ± SD across held-out subjects)\n",
              "subject_z = z-scored over all of a subject's windows; rest_z = z-scored against "
              "the subject's rest windows only (WESAD: baseline); raw = no per-subject scaling.\n",
              _md(comp, ["normalization", "features", "model", "n_features",
                         "acc_mean", "acc_sd", "f1_mean", "f1_sd"]), ""]
    per_all = pd.concat(per_all, ignore_index=True)
    per_all.to_csv(C.RESULTS_DIR / "per_subject_scores.csv", index=False)
    tests = _paired_tests(per_all)
    tests.to_csv(C.RESULTS_DIR / "paired_tests.csv", index=False)
    lines += ["### 1b. Paired per-subject comparison (Wilcoxon signed-rank on macro-F1, 15 subjects)\n",
              "mean_diff = mean of (A − B) across subjects; wins/ties/losses count subjects where "
              "A is better / equal / worse. Two-sided p, no multiple-comparison correction.\n",
              _md(tests, ["normalization", "model", "A", "B", "mean_diff", "wins", "ties",
                          "losses", "p_value"]), ""]

    print("\n[1c] Permutation test (labels shuffled within subject, subject_z, logreg)")
    perm = pd.DataFrame([{"features": g, **_permutation_test(w_norm, cols[g], test_mask=w_score)}
                         for g in GROUPS])
    perm.to_csv(C.RESULTS_DIR / "permutation_test.csv", index=False)
    print(perm.round(3).to_string(index=False))
    lines += ["### 1c. Permutation test (is the score above chance?)\n",
              "Stress labels shuffled within each subject, LOSO rerun "
              f"{perm.n_perm.iloc[0]} times. null_mean = chance-level F1 for this pipeline.\n",
              _md(perm, ["features", "model", "observed_f1", "null_mean", "null_95pct", "p_value"]), ""]

    # ---------------- Experiment 2: top-k wrist features (selection inside each fold)
    print("\n[2] Top-k wrist features (MI selection inside each training fold)")
    wc = cols["wrist"]
    ks = sorted({k for k in [1, 2, 3, 5, 8, 12] if k < len(wc)} | {len(wc)})
    rows = []
    for m in MODELS:
        for k in ks:
            per, yt, yp = loso(w_norm, wc, partial(topk_model, k, m), test_mask=w_score)
            rows.append(_summ(per, yt, yp, model=m, k=k))
            print(f"  {m:6s} k={k:2d}  F1 {rows[-1]['f1_mean']:.3f}")
    topk = pd.DataFrame(rows)
    topk.to_csv(C.RESULTS_DIR / "topk_wrist.csv", index=False)
    _plot_topk(topk, len(wc))
    # which features are picked (k=5) across folds
    k5 = min(5, len(wc))
    picks = pd.Series(0, index=wc)
    X, y, g = w_norm[wc].to_numpy(), w_norm.stress.to_numpy(), w_norm.subject.to_numpy()
    for tr, _ in LeaveOneGroupOut().split(X, y, g):
        p = topk_model(k5, "logreg").fit(X[tr], y[tr])
        picks[np.array(wc)[p.named_steps["sel"].get_support()]] += 1
    picks = (picks / len(np.unique(g))).sort_values(ascending=False)
    picks.rename("fraction_of_folds_selected").to_csv(C.RESULTS_DIR / "topk_selected_features.csv")
    lines += [f"## 2. Top-k wrist features (subject-normalised; k={len(wc)} = all wrist)\n",
              _md(topk, ["model", "k", "acc_mean", "f1_mean", "f1_sd"]),
              f"\nMost often selected wrist features (k={k5}): " +
              ", ".join(f"{pretty(f)} ({v:.0%})" for f, v in picks.head(k5).items()), ""]

    # ---------------- Experiment 3: external test on PhysioNet
    pp = C.PROCESSED_DIR / "physionet_features.csv"
    if physio is None and pp.exists():
        physio = pd.read_csv(pp)
    if physio is not None and len(physio):
        lines += _external(w_norm, w_rest, wesad, physio, wc, picks.index[:k5].tolist())
    else:
        print("\n[3] Skipped external test (no processed/physionet_features.csv)")

    (C.RESULTS_DIR / "summary.md").write_text("\n".join(lines))
    print(f"\nSaved results to {C.RESULTS_DIR} (see summary.md)")


def _paired_tests(per_all):
    """Wilcoxon signed-rank test on per-subject macro-F1 for each pair of feature sets."""
    rows = []
    for (norm, m), d in per_all.groupby(["normalization", "model"], sort=False):
        f1 = d.pivot(index="subject", columns="features", values="f1_macro")
        for a, b in [("wrist", "chest"), ("wrist", "combined"), ("chest", "combined")]:
            diff = (f1[a] - f1[b]).round(10)
            p = wilcoxon(f1[a], f1[b]).pvalue if (diff != 0).any() else 1.0
            rows.append({"normalization": norm, "model": m, "A": a, "B": b,
                         "mean_diff": diff.mean(), "wins": int((diff > 0).sum()),
                         "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()),
                         "p_value": p})
    return pd.DataFrame(rows)


def _permutation_test(df, cols, model="logreg", n_perm=200, test_mask=None):
    """Chance level of LOSO macro-F1 for this exact pipeline: shuffle the stress labels
    WITHIN each subject (keeps each person's stress share), rerun LOSO, repeat.
    p = (1 + #null runs >= observed) / (n_perm + 1)."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    fit = partial(make_model, model)
    observed = loso(df, cols, fit, test_mask)[0].f1_macro.mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        d = df.copy()
        d["stress"] = d.groupby("subject")["stress"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        null[i] = loso(d, cols, fit, test_mask)[0].f1_macro.mean()
    return {"model": model, "observed_f1": observed, "null_mean": null.mean(),
            "null_95pct": np.percentile(null, 95),
            "p_value": (1 + (null >= observed).sum()) / (n_perm + 1), "n_perm": n_perm}


def _by_phase(te, setting, norm, m, name):
    """Share of windows predicted 'stress' in each PhysioNet phase (= detection rate for
    stress phases, false-alarm rate for rest phases)."""
    out = []
    for (v, ph), d in te.groupby(["version", "phase"]):
        out.append({"setting": setting, "normalization": norm, "model": m, "features": name,
                    "version": v, "phase": ph, "true_label": "stress" if d.stress.iloc[0] else "non-stress",
                    "n_windows": len(d), "n_subjects": d.subject.nunique(),
                    "frac_predicted_stress": d.pred.mean()})
    return out


def _external(w_norm, w_rest, wesad_raw, physio, wc, top_feats):
    print("\n[3] External test: train on all WESAD (wrist) -> test on PhysioNet")
    feats = [c for c in wc if c in physio.columns and physio[c].isna().mean() < 0.3]
    p_cal, p_score = calibration_split(physio)
    p_norm = subject_normalize(physio, feats)
    p_rest = rest_normalize(physio, feats, p_cal)
    rows, phase_rows = [], []
    for norm, tr_df, te_all in [("subject_z", w_norm, p_norm), ("rest_z", w_rest, p_rest),
                                ("raw", wesad_raw, physio)]:
        te_df = te_all[p_score]                       # never score calibration windows
        for m in MODELS:
            for name, fs in [("all wrist", feats), (f"top-{len(top_feats)} wrist",
                                                    [f for f in top_feats if f in feats])]:
                model = make_model(m).fit(tr_df[fs], tr_df.stress)
                te = te_df.assign(pred=model.predict(te_df[fs]))
                per = pd.DataFrame([{"subject": s, **_metrics(d.stress, d.pred)}
                                    for s, d in te.groupby("subject") if d.stress.nunique() == 2])
                r = _summ(per, te.stress, te.pred, setting="WESAD -> PhysioNet",
                          normalization=norm, model=m, features=name)
                for v, d in te.groupby("version"):
                    r[f"pooled_f1_{v}"] = f1_score(d.stress, d.pred, average="macro")
                rows.append(r)
                phase_rows += _by_phase(te, "WESAD -> PhysioNet", norm, m, name)
                print(f"  {norm:9s} {m:6s} {name:13s} acc {r['pooled_acc']:.3f} "
                      f"F1 {r['pooled_f1']:.3f}")
        # reference: how well wrist features work INSIDE PhysioNet (LOSO)
        if norm in ("subject_z", "rest_z"):
            for m in MODELS:
                per, yt, yp = loso(te_all, feats, partial(make_model, m), test_mask=p_score)
                rows.append(_summ(per, yt, yp, setting="PhysioNet LOSO (reference)",
                                  normalization=norm, model=m, features="all wrist"))
    ext = pd.DataFrame(rows)
    ext.to_csv(C.RESULTS_DIR / "external_physionet.csv", index=False)
    _plot_external(ext)
    ph = pd.DataFrame(phase_rows)
    ph.to_csv(C.RESULTS_DIR / "external_by_phase.csv", index=False)
    _plot_phase(ph)
    size = _response_size(wesad_raw, physio)
    size.to_csv(C.RESULTS_DIR / "response_size.csv", index=False)
    _plot_response_size(size)
    show = ph[(ph.model == "logreg") & (ph.features == "all wrist")]
    wide = show.pivot_table(index=["version", "phase", "true_label", "n_windows"],
                            columns="normalization", values="frac_predicted_stress").reset_index()
    wide.columns.name = None
    print("\n  Share of windows predicted 'stress' by PhysioNet phase (logreg, all wrist):")
    print(wide.round(3).to_string(index=False))
    return ["## 3. External test on PhysioNet (wrist only)\n",
            f"PhysioNet: {physio.subject.nunique()} subjects, {len(physio)} windows, "
            f"{physio.stress.mean():.1%} stress.\n",
            _md(ext, ["setting", "normalization", "model", "features",
                      "pooled_acc", "pooled_f1", "f1_mean", "f1_sd"]), "",
            "### 3b. Share of windows predicted 'stress', by PhysioNet phase "
            "(WESAD-trained logistic regression, all wrist features)\n",
            "For stress phases this is the detection rate; for baseline/rest it is the false-alarm rate.\n",
            _md(wide, list(wide.columns)), "",
            "### 3c. Size of the stress response (raw wrist features, median across subjects)\n",
            "shift = stress mean − rest mean; in_rest_sd = shift / SD of that subject's rest windows. "
            "Rest = WESAD baseline; PhysioNet baseline + rests (and baseline only, for comparison).\n",
            _md(size, list(size.columns)), ""]


RESPONSE_FEATS = ["wrist_hr_mean", "wrist_ibi_mean", "wrist_eda_mean", "wrist_eda_max",
                  "wrist_scr_rate", "wrist_eda_phasic_std"]


def _response_size(wesad, physio):
    """How big is the stress response, in raw units and in units of each person's rest
    variability? Median across subjects."""
    rows = []
    sets = [("WESAD", wesad, wesad.condition == "baseline", "baseline"),
            ("PhysioNet", physio, physio.stress == 0, "baseline + rests"),
            ("PhysioNet", physio, physio.phase == "baseline", "baseline only")]
    for f in RESPONSE_FEATS:
        for name, d, rest, ref in sets:
            st = d[d.stress == 1].groupby("subject")[f].mean()
            rm = d[rest].groupby("subject")[f].mean()
            rs = d[rest].groupby("subject")[f].std()
            shift = (st - rm).dropna()
            ratio = (shift / rs.replace(0, np.nan)).dropna()
            rows.append({"feature": f, "dataset": name, "rest_reference": ref,
                         "shift": shift.median(), "rest_sd": rs.median(),
                         "in_rest_sd": ratio.median(), "n_subjects": len(ratio)})
    return pd.DataFrame(rows)


def _plot_response_size(size):
    d = size[size.rest_reference != "baseline only"]
    feats = RESPONSE_FEATS
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(feats)); wdt = 0.38
    for i, (ds, col) in enumerate([("WESAD", "#2a9d8f"), ("PhysioNet", "#e9c46a")]):
        v = d[d.dataset == ds].set_index("feature").loc[feats, "in_rest_sd"].abs()
        b = ax.bar(x + (i - 0.5) * wdt, v, wdt, color=col, label=ds)
        ax.bar_label(b, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x, [pretty(f) for f in feats], fontsize=8)
    ax.set_ylabel("|stress − rest| in rest SDs (median)")
    ax.set_title("The stress response is much larger in WESAD than in PhysioNet")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_response_size.png", dpi=150); plt.close(fig)


def _plot_phase(ph):
    d = ph[(ph.model == "logreg") & (ph.features == "all wrist") & (ph.n_windows >= 5)]
    order = [("V1", "baseline"), ("V1", "rest1"), ("V1", "rest2"), ("V1", "stroop"), ("V1", "tmct"),
             ("V2", "baseline"), ("V2", "rest1"), ("V2", "rest2"), ("V2", "tmct")]
    order = [o for o in order if ((d.version == o[0]) & (d.phase == o[1])).any()]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(order)); wdt = 0.27
    for i, (norm, col) in enumerate([("subject_z", "#2a9d8f"), ("rest_z", "#264653"),
                                     ("raw", "#bdbdbd")]):
        v = [d[(d.version == a) & (d.phase == b) & (d.normalization == norm)]
             .frac_predicted_stress.iloc[0] for a, b in order]
        ax.bar(x + (i - 1) * wdt, v, wdt, color=col, label=norm)
    stress = {"stroop", "tmct"}
    ax.set_xticks(x, [f"{a}\n{b}" + (" *" if b in stress else "") for a, b in order], fontsize=8)
    ax.set_ylabel("Share of windows predicted 'stress'"); ax.set_ylim(0, 1)
    ax.set_title("WESAD-trained wrist model on PhysioNet, by phase (* = stress phase)")
    ax.legend(title="normalization", fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_phase_detection.png", dpi=150); plt.close(fig)


# ---------------------------------------------------------------- plots / tables

def _md(df, cols):
    d = df[cols].copy()
    for c in d.select_dtypes("float"):
        if not c.startswith(("n_", "k")):
            d[c] = d[c].map(lambda v: f"{v:.3f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)
    body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.values)
    return head + "\n" + body


def _plot_comparison(comp):
    d = comp[comp.normalization == "subject_z"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(GROUPS)); wdt = 0.36
    for i, (m, col) in enumerate(zip(MODELS, ["#8ab17d", "#2a9d8f"])):
        s = d[d.model == m].set_index("features").loc[GROUPS]
        b = ax.bar(x + (i - 0.5) * wdt, s.f1_mean, wdt, yerr=s.f1_sd, capsize=4,
                   color=col, label=MODEL_LABEL[m])
        ax.bar_label(b, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(x, ["Wrist only", "Chest only", "Wrist + chest"])
    ax.set_ylabel("Macro F1 (LOSO, mean ± SD)"); ax.set_ylim(0, 1.08)
    ax.set_title("Stress vs. non-stress detection on WESAD")
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_model_comparison.png", dpi=150)
    plt.close(fig)


def _plot_confusions(preds):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, g in zip(axes, GROUPS):
        yt, yp = preds[(g, "rf")]
        cm = confusion_matrix(yt, yp, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["non-stress", "stress"]); ax.set_yticks([0, 1], ["non-stress", "stress"])
        ax.set_xlabel("predicted"); ax.set_title(f"{g} (random forest)")
    axes[0].set_ylabel("true")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "confusion_matrices.png", dpi=150); plt.close(fig)


def _plot_topk(topk, n_all):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, col in zip(MODELS, ["#8ab17d", "#2a9d8f"]):
        d = topk[topk.model == m]
        ax.errorbar(d.k, d.f1_mean, yerr=d.f1_sd, marker="o", capsize=3, color=col,
                    label=MODEL_LABEL[m])
    ax.set_xlabel(f"Number of wrist features kept (all = {n_all})")
    ax.set_ylabel("Macro F1 (LOSO)"); ax.set_ylim(0, 1.05)
    ax.set_title("How many wrist features are needed?")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_topk_wrist.png", dpi=150); plt.close(fig)


def _plot_external(ext):
    d = ext[(ext.normalization == "subject_z") & (ext.features == "all wrist")]
    labels = [f"{'Train WESAD → test PhysioNet' if s.startswith('WESAD') else 'PhysioNet LOSO'}"
              f"\n{MODEL_LABEL[m]}" for s, m in zip(d.setting, d.model)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b = ax.bar(labels, d.pooled_f1, color=["#e9c46a" if s.startswith("WESAD") else "#bdbdbd"
                                           for s in d.setting])
    ax.bar_label(b, fmt="%.2f", padding=2)
    ax.axhline(0.5, color="grey", ls=":", lw=1)
    ax.set_ylabel("Macro F1 (pooled)"); ax.set_ylim(0, 1.05)
    ax.set_title("Do wrist models generalise to a new study and stressor?")
    ax.tick_params(axis="x", labelsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_external.png", dpi=150); plt.close(fig)
