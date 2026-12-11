"""Objective 1: which physiological measurements distinguish stress?

Outputs (results/ and results/figures/):
  condition_means.csv            mean of each feature per condition (raw units)
  feature_importance.csv         mutual information + LOSO permutation importance
  subject_consistency.csv        per-subject effect size (stress vs baseline) and sign agreement
  fig_boxplots_top_features.png  top features by condition (subject-normalised)
  fig_correlation.png            feature correlation heatmap
  fig_importance.png             MI and permutation importance side by side
  fig_subject_consistency.png    effect-size heatmap, subjects x features
  modality_importance.csv / fig_modality_importance.png  shuffle a whole sensor modality at once
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score

from . import config as C
from .common import feature_cols, drop_bad_cols, subject_normalize, make_model, pretty

COND_ORDER = ["baseline", "stress", "amusement"]
COND_COLORS = {"baseline": "#90be6d", "stress": "#e76f51", "amusement": "#577590"}


def cohens_d(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def run(df=None):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = df if df is not None else pd.read_csv(C.PROCESSED_DIR / "wesad_features.csv")
    cols = drop_bad_cols(df, feature_cols(df, "combined"))
    wrist = [c for c in cols if c.startswith("wrist_")]
    print(f"{len(cols)} usable features ({len(wrist)} wrist, {len(cols) - len(wrist)} chest)")

    # ---- descriptive table in raw units
    cm = df.groupby("condition")[cols].mean().T.reindex(columns=COND_ORDER)
    cm.to_csv(C.RESULTS_DIR / "condition_means.csv")

    dn = subject_normalize(df, cols)
    y = dn["stress"].to_numpy()
    # X keeps its missing values: the held-out loops below use make_model("rf"), whose imputer is
    # fit on the training subjects only, so the held-out subject never shapes the fill values.
    X = dn[cols].to_numpy()

    # ---- mutual information (pooled, subject-normalised). Descriptive only (no held-out
    # subject is scored), so imputing over all windows is fine here.
    X_mi = SimpleImputer(strategy="median").fit_transform(X)
    mi = pd.Series(mutual_info_classif(X_mi, y, random_state=C.RANDOM_STATE), index=cols)

    # ---- permutation importance on held-out subjects (RF trained on the other subjects)
    perm = []
    for tr, te in LeaveOneGroupOut().split(X, y, dn["subject"]):
        if len(np.unique(y[te])) < 2:
            continue
        m = make_model("rf").fit(X[tr], y[tr])
        r = permutation_importance(m, X[te], y[te], scoring="f1_macro", n_repeats=5,
                                   random_state=C.RANDOM_STATE, n_jobs=-1)
        perm.append(r.importances_mean)
    perm = pd.Series(np.mean(perm, axis=0), index=cols)

    # ---- modality-level permutation importance: shuffle ALL features of one measurement
    # together (e.g. every wrist-EDA feature). Robust to correlated features within a modality.
    mod = pd.Series({c: modality(c) for c in cols})
    mod_imp = {m: [] for m in mod.unique()}
    rng = np.random.default_rng(C.RANDOM_STATE)
    for tr, te in LeaveOneGroupOut().split(X, y, dn["subject"]):
        if len(np.unique(y[te])) < 2:
            continue
        mdl = make_model("rf").fit(X[tr], y[tr])
        base = f1_score(y[te], mdl.predict(X[te]), average="macro")
        for m in mod_imp:
            idx = np.where(mod.values == m)[0]
            drops = []
            for _ in range(5):
                Xp = X[te].copy()
                Xp[:, idx] = Xp[rng.permutation(len(te))][:, idx]  # rows shuffled jointly
                drops.append(base - f1_score(y[te], mdl.predict(Xp), average="macro"))
            mod_imp[m].append(np.mean(drops))
    mod_imp = pd.DataFrame({"importance": {m: np.mean(v) for m, v in mod_imp.items()},
                            "sd_across_subjects": {m: np.std(v) for m, v in mod_imp.items()},
                            "n_features": mod.value_counts()}).sort_values("importance",
                                                                           ascending=False)
    mod_imp.to_csv(C.RESULTS_DIR / "modality_importance.csv")
    print("\nModality importance (drop in macro-F1 when the whole modality is shuffled):")
    print(mod_imp.round(4).to_string())
    _modality_plot(mod_imp)

    imp = pd.DataFrame({"mutual_info": mi, "perm_importance": perm})
    imp["mi_rank"] = imp.mutual_info.rank(ascending=False)
    imp["perm_rank"] = imp.perm_importance.rank(ascending=False)
    imp["sensor"] = ["wrist" if c.startswith("wrist_") else "chest" for c in imp.index]
    imp = imp.sort_values("mutual_info", ascending=False)
    imp.to_csv(C.RESULTS_DIR / "feature_importance.csv")
    print("\nTop 10 features by mutual information:")
    print(imp.head(10)[["mutual_info", "perm_importance", "sensor"]].round(4).to_string())

    # ---- per-subject consistency: does the feature move the same way in everyone?
    eff = {}
    for sid, g in df.groupby("subject"):
        eff[sid] = {c: cohens_d(g.loc[g.condition == "stress", c],
                                g.loc[g.condition == "baseline", c]) for c in cols}
    eff = pd.DataFrame(eff).T  # subjects x features
    med_sign = np.sign(eff.median())
    cons = pd.DataFrame({"median_d": eff.median(),
                         "sign_agreement": (np.sign(eff) == med_sign).mean()})
    cons = cons.sort_values("median_d", key=np.abs, ascending=False)
    cons.to_csv(C.RESULTS_DIR / "subject_consistency.csv")
    eff.to_csv(C.RESULTS_DIR / "subject_effect_sizes.csv")

    # ---- figures
    top = imp.index[:8].tolist()
    _boxplots(dn, top)
    _corr(dn, imp.index[:20].tolist())
    _importance(imp.head(15))
    _consistency(eff, cons.index[:15].tolist())
    print(f"\nFigures in {C.FIG_DIR}")
    return imp, cons


def modality(col):
    sensor, rest = col.split("_", 1)
    if rest.startswith(("hr_", "ibi", "sdnn", "rmssd", "pnn50")):
        kind = "heart (BVP)" if sensor == "wrist" else "heart (ECG)"
    elif rest.startswith(("eda", "scr")):
        kind = "EDA"
    elif rest.startswith("temp"):
        kind = "temperature"
    elif rest.startswith("acc"):
        kind = "movement (ACC)"
    elif rest.startswith("resp"):
        kind = "respiration"
    else:
        kind = "other"
    return f"{sensor} {kind}"


def _modality_plot(mi):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    col = ["#2a9d8f" if i.startswith("wrist") else "#264653" for i in mi.index]
    ax.barh(mi.index, mi.importance, xerr=mi.sd_across_subjects, color=col, capsize=3)
    ax.invert_yaxis(); ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("Drop in macro-F1 when the modality is shuffled (held-out subjects)")
    ax.set_title("Which measurements matter? (random forest, wrist + chest)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_modality_importance.png", dpi=150)
    plt.close(fig)


def _boxplots(dn, feats):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, f in zip(axes.ravel(), feats):
        data = [dn.loc[dn.condition == c, f].dropna() for c in COND_ORDER]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, c in zip(bp["boxes"], COND_ORDER):
            patch.set_facecolor(COND_COLORS[c]); patch.set_alpha(0.8)
        ax.set_xticks([1, 2, 3], COND_ORDER, fontsize=8)
        ax.set_title(pretty(f), fontsize=9)
        ax.axhline(0, color="grey", lw=0.5)
    fig.suptitle("Top features by condition (z-scored within each subject)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_boxplots_top_features.png", dpi=150)
    plt.close(fig)


def _corr(dn, feats):
    cm = dn[feats].corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    lab = [pretty(f) for f in feats]
    ax.set_xticks(range(len(feats)), lab, rotation=90, fontsize=7)
    ax.set_yticks(range(len(feats)), lab, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation among the 20 most informative features")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_correlation.png", dpi=150); plt.close(fig)


def _importance(imp):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    lab = [pretty(f) for f in imp.index]
    col = ["#2a9d8f" if s == "wrist" else "#264653" for s in imp.sensor]
    axes[0].barh(lab, imp.mutual_info, color=col); axes[0].set_xlabel("Mutual information")
    axes[1].barh(lab, imp.perm_importance, color=col)
    axes[1].set_xlabel("Permutation importance (drop in macro-F1, held-out subjects)")
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color="#2a9d8f", label="wrist"),
                            Patch(color="#264653", label="chest")], loc="lower right")
    fig.suptitle("Feature importance for stress vs. non-stress (WESAD)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_importance.png", dpi=150); plt.close(fig)


def _consistency(eff, feats):
    e = eff[feats]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    lim = np.nanpercentile(np.abs(e.values), 95)
    im = ax.imshow(e.T, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(e.index)), e.index, fontsize=8)
    ax.set_yticks(range(len(feats)), [pretty(f) for f in feats], fontsize=8)
    fig.colorbar(im, ax=ax, label="Cohen's d (stress − baseline)")
    ax.set_title("Is the stress response consistent across participants?")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_subject_consistency.png", dpi=150)
    plt.close(fig)
