"""
Explainability. The brief says "as explainable as possible", so every claim we
make about the physics has a figure behind it.

  1. depth-3 decision tree, exported as a readable rule set
  2. logistic-regression coefficients on standardised features, signs read
     physically (Le should push toward LOWER regimes; SL and sigma toward higher)
  3. SHAP (TreeExplainer on the random forest) -- bar + beeswarm
  4. permutation importance with the collinear {Tb, sigma, gamma} group
     permuted TOGETHER, otherwise the importance is split three ways and the
     whole group looks unimportant
  5. physically-consistent 2-D partial dependence over (SL, Le): the derived
     features d_flame = D/SL, Fr and beta_Le are RECOMPUTED on the grid rather
     than held fixed, so the surface is a real mixture sweep and not an
     impossible one. This is the model's own version of Fig. 5.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES, TABLES, G_CM_S2, REGIME_ORDER
from features import FEATURE_SETS
from metrics import ordinal_metrics
from figures import CMAP, NORM, REGIME_COLORS

COLLINEAR_GROUP = ["Tb", "sigma", "gamma"]


# ---------------------------------------------------------------------
def tree_rules(pipe, feature_names, out_png, out_txt, class_names, title):
    clf = pipe.named_steps["clf"]
    fig, ax = plt.subplots(figsize=(15, 7))
    plot_tree(clf, feature_names=feature_names, class_names=class_names,
              filled=True, rounded=True, fontsize=7, impurity=False, ax=ax)
    ax.set_title(title, fontsize=10)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    Path(out_txt).write_text(
        export_text(clf, feature_names=list(feature_names), decimals=3))


def logistic_coefficients(pipe, feature_names, out_png, out_csv, class_labels):
    clf = pipe.named_steps["clf"]
    coefs = clf.coef_
    rows = []
    for i, cls in enumerate(class_labels if coefs.shape[0] > 1 else [class_labels[-1]]):
        for f, c in zip(feature_names, coefs[i]):
            rows.append({"class": cls, "feature": f, "coefficient": float(c)})
    C = pd.DataFrame(rows)
    C.to_csv(out_csv, index=False)
    piv = C.pivot(index="feature", columns="class", values="coefficient")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    piv.plot.barh(ax=ax, width=.8, colormap="coolwarm")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("coefficient on standardised feature")
    ax.set_title("Logistic-regression coefficients (signed, physical reading)",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=7, title=None)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return C


def grouped_permutation_importance(pipe, X, y, feature_names, scorer,
                                   groups=None, n_repeats=30, seed=0):
    """Permute correlated columns jointly. Returns a tidy dataframe."""
    rng = np.random.default_rng(seed)
    base = scorer(y, pipe.predict(X))
    groups = groups or {}
    grouped_cols = set(sum(groups.values(), []))
    items = [(f, [f]) for f in feature_names if f not in grouped_cols]
    items += [(name, cols) for name, cols in groups.items()]
    rows = []
    for name, cols in items:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for c in cols:
                Xp[c] = Xp[c].to_numpy()[perm]
            drops.append(base - scorer(y, pipe.predict(Xp)))
        rows.append({"feature": name, "importance": float(np.mean(drops)),
                     "std": float(np.std(drops)), "n_cols": len(cols)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def plot_permutation_importance(P, out_png, title):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    P = P.sort_values("importance")
    ax.barh(P.feature, P.importance, xerr=P["std"], color="#40C057",
            error_kw=dict(lw=.8))
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("drop in QWK when permuted")
    ax.set_title(title, fontsize=9)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def shap_plots(pipe, X, feature_names, prefix, class_names):
    try:
        import shap
    except ImportError:
        print("  shap not installed - skipping SHAP figures")
        return None
    # Pipeline slicing returns an object sklearn treats as unfitted, so walk
    # the fitted steps by hand.
    Xt = X
    for _, step in pipe.steps[:-1]:
        Xt = step.transform(Xt)
    Xt = pd.DataFrame(np.asarray(Xt), columns=feature_names)
    expl = shap.TreeExplainer(pipe.named_steps["clf"])
    sv = expl.shap_values(Xt)
    sv = np.asarray(sv)
    if sv.ndim == 3:                      # (n, features, classes)
        mean_abs = np.abs(sv).mean(axis=(0, 2))
        sv_single = sv[:, :, -1]          # most-unstable class
    else:
        mean_abs = np.abs(sv).mean(axis=0)
        sv_single = sv
    imp = (pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
             .sort_values("mean_abs_shap", ascending=False))
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.barh(imp.feature[::-1], imp.mean_abs_shap[::-1], color="#7048E8")
    ax.set_xlabel("mean |SHAP value| (all classes)")
    ax.set_title("Global SHAP importance - random forest", fontsize=9)
    fig.savefig(FIGURES / f"{prefix}_shap_bar.png", bbox_inches="tight")
    plt.close(fig)

    plt.figure()
    shap.summary_plot(sv_single, Xt, feature_names=feature_names, show=False,
                      plot_size=(6.4, 4.6))
    plt.title(f"SHAP beeswarm - contribution to '{class_names[-1]}'", fontsize=9)
    plt.savefig(FIGURES / f"{prefix}_shap_beeswarm.png", bbox_inches="tight")
    plt.close("all")
    imp.to_csv(TABLES / f"{prefix}_shap_importance.csv", index=False)
    return imp


# ---------------------------------------------------------------------
def physical_pdp_grid(df_ref: pd.DataFrame, sl_grid, le_grid, all_cols):
    """Build a physically consistent (SL, Le) sweep.

    For every reference mixture we overwrite SL and Le and RECOMPUTE the
    features that are functions of them (d_flame = D/SL, Fr = SL^3/(g D),
    beta_Le = 0.5 beta (Le-1)/Le, L_M = Ma*d_flame). Everything else keeps the
    reference mixture's value; the surface is then averaged over references,
    which is exactly a partial-dependence average but over reachable states.
    """
    frames = []
    for sl in sl_grid:
        for le in le_grid:
            d = df_ref.copy()
            d["SL"] = sl
            d["Le"] = le
            d["d_flame"] = d["D"] / sl
            d["Fr"] = sl**3 / (G_CM_S2 * d["D"])
            d["log_Fr"] = np.log10(d["Fr"])
            d["beta_Le"] = 0.5 * d["beta"] * (le - 1.0) / le
            d["L_M"] = d["Ma"] * d["d_flame"]
            d["_sl"], d["_le"] = sl, le
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def pdp_sl_le(pipe, df_ref, all_cols, out_png, exp_points=None,
              title="Model regime surface over $(S_L, Le)$"):
    sl_grid = np.linspace(5, 60, 56)
    le_grid = np.linspace(0.70, 1.95, 46)
    G = physical_pdp_grid(df_ref, sl_grid, le_grid, all_cols)
    G["pred"] = pipe.predict(G[all_cols])
    surf = (G.groupby(["_le", "_sl"]).pred.mean()
              .unstack("_sl").reindex(index=le_grid, columns=sl_grid))
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    im = ax.pcolormesh(sl_grid, le_grid, surf.to_numpy(), cmap=CMAP, norm=NORM,
                       shading="nearest")
    cb = fig.colorbar(im, ax=ax, ticks=range(1, 7))
    cb.ax.set_yticklabels(REGIME_ORDER)
    cb.set_label("mean predicted regime")
    if exp_points is not None:
        for split, mk, ec in [("TRAIN", "o", "k"), ("TEST", "D", "w")]:
            s = exp_points[exp_points.split == split]
            ax.plot(s.crit_exp, s.Le, mk, mfc="none", mec=ec, mew=1.8, ms=9,
                    ls="", label=f"experimental critical $S_L$ ({split.lower()})")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_xlabel("$S_L$  (cm/s)")
    ax.set_ylabel("Lewis number, Le")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return surf


def fig_ma_imputation(imp, X_known, out_png):
    """Eq. (7) imputation quality: fitted vs tabulated Ma."""
    known = X_known["Ma"].notna()
    from impute_ma import _design
    pred = imp.reg_.predict(_design(X_known[known]))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot(X_known["Ma"][known], pred, "o", ms=6, color="#1c7ed6", alpha=.8)
    lo = float(min(X_known["Ma"][known].min(), pred.min())) - .3
    hi = float(max(X_known["Ma"][known].max(), pred.max())) + .3
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("tabulated Ma"); ax.set_ylabel("Eq. (7) regression Ma")
    ax.set_title(f"Markstein imputation, training fuels only\n"
                 f"$R^2$ = {imp.r2_:.3f} on {imp.n_known_} rows", fontsize=9)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
