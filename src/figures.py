"""
All report figures. Regenerates from results/tables/ + a few refits.

  fig01_regime_map          our reproduction of the paper's Fig. 5
  fig02_critical_sl_vs_Le   our reproduction of Fig. 6 + the fitted rule
  fig03_confusion_*         confusion matrices for the headline models
  fig04_metrics_bar         ordinal metrics across models, Task A
  fig05_pdp_SL_Le           2-D partial dependence -- the model's own Fig. 5
  fig06_crit_sl_pred_vs_exp predicted vs experimental critical SL
  fig07_tree                depth-3 decision tree rule set
  fig08_logreg_coefs        standardised logistic coefficients, signed
  fig09_shap_*              SHAP bar + beeswarm (random forest)
  fig10_perm_importance     permutation importance, collinear group permuted together
  fig11_ma_imputation       Eq. (7) Markstein imputation quality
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
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIGURES, TABLES, REGIME_ORDER, IDX_TO_REGIME, SL_STEP

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})

REGIME_COLORS = ["#4C6EF5", "#15AABF", "#40C057", "#FAB005", "#FD7E14", "#E03131"]
CMAP = ListedColormap(REGIME_COLORS)
NORM = BoundaryNorm(np.arange(0.5, 7.5), CMAP.N)


def _block_label(fuel, dil, phi, Le):
    f = {"CH4": "CH$_4$", "C2H4": "C$_2$H$_4$", "C3H8": "C$_3$H$_8$"}[fuel]
    d = {"N2": "N$_2$", "CO2": "CO$_2$"}[dil]
    return f"{f}/{d}\n$\\phi$={phi}\nLe={Le:.2f}"


def fig_regime_map(df, path=None):
    """Fig. 5 reproduction: regime vs SL for each of the 12 blocks."""
    # Fuels run CH4 | C2H4 | C3H8 left-to-right, as in the paper's Fig. 5.
    fuel_rank = {"CH4": 0, "C2H4": 1, "C3H8": 2}
    order = (df.groupby(["fuel", "diluent", "phi"])
               .agg(Le=("Le", "mean")).reset_index()
               .assign(_r=lambda d: d.fuel.map(fuel_rank))
               .sort_values(["_r", "diluent", "phi"]))
    fig, axes = plt.subplots(1, len(order), figsize=(15, 5), sharey=True)
    for ax, (_, b) in zip(axes, order.iterrows()):
        g = df[(df.fuel == b.fuel) & (df.diluent == b.diluent)
               & (df.phi == b.phi)].sort_values("SL")
        ax.scatter(np.zeros(len(g)), g.SL, c=g.y_A, cmap=CMAP, norm=NORM,
                   s=110, marker="s", edgecolor="k", linewidth=0.4)
        hit = g.y_A >= 5
        if hit.any():
            ax.axhline(g.SL[hit].min(), ls="--", color="k", lw=1.2)
        ax.set_xticks([])
        ax.set_xlabel(_block_label(b.fuel, b.diluent, b.phi, b.Le), fontsize=7.5)
        ax.set_title("TEST" if b.fuel == "C2H4" else "train", fontsize=7,
                     color="#E03131" if b.fuel == "C2H4" else "#666")
    axes[0].set_ylabel("$S_L$  (cm/s)")
    handles = [plt.Line2D([], [], marker="s", ls="", markersize=8,
                          markerfacecolor=c, markeredgecolor="k",
                          label=f"Regime {r}")
               for c, r in zip(REGIME_COLORS, REGIME_ORDER)]
    handles.append(plt.Line2D([], [], ls="--", color="k", label="critical $S_L$"))
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Regime map reproduced from the transcribed Appendix "
                 "(cf. Dubey et al. 2020, Fig. 5)", y=1.13, fontsize=10)
    fig.savefig(path or FIGURES / "fig01_regime_map.png")
    plt.close(fig)


def fig_critical_sl_vs_Le(path=None):
    """Fig. 6 reproduction + the fitted two-term physics rule."""
    B = pd.read_csv(TABLES / "physics_baseline_blocks.csv")
    info = json.loads((TABLES / "physics_baseline.json").read_text())
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for dil, colour, mark in [("N2", "#1c7ed6", "o"), ("CO2", "#f03e3e", "s")]:
        for split, fill in [("TRAIN", "full"), ("TEST", "none")]:
            s = B[(B.diluent == dil) & (B.split == split)]
            if s.empty:
                continue
            ax.plot(s.Le, s.crit_exp, mark, color=colour, fillstyle=fill,
                    markersize=10, ls="", markeredgewidth=1.6,
                    label=f"{dil} ({'train' if split=='TRAIN' else 'held-out C$_2$H$_4$'})")
    le = np.linspace(B.Le.min() - 0.05, B.Le.max() + 0.05, 50)
    c = info["coef"]; a = info["intercept"]
    ax.plot(le, a + c["Le"] * le, "-", color="#1c7ed6", lw=1.4, alpha=.7)
    ax.plot(le, a + c["Le"] * le + c["is_CO2"], "-", color="#f03e3e", lw=1.4, alpha=.7)
    ax.set_xlabel("Lewis number, Le")
    ax.set_ylabel("critical $S_L$  (cm/s)")
    ax.set_title("Critical $S_L$ vs Le (cf. Fig. 6)\n"
                 + info["formula"], fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path or FIGURES / "fig02_critical_sl_vs_Le.png")
    plt.close(fig)


def fig_confusion(cm: pd.DataFrame, title: str, fname: str, labels=None):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    M = cm.to_numpy()
    ax.imshow(M, cmap="Blues")
    labels = labels or [c.replace("pred ", "") for c in cm.columns]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > M.max() * 0.55 else "black")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    fig.savefig(FIGURES / fname)
    plt.close(fig)


def fig_metrics_bar(res: pd.DataFrame, path=None):
    d = res[(res.task == "A") & (res.feature_set == "physics")].copy()
    d["label"] = d.model + " (" + d.framing + ")"
    d = d.sort_values("test_qwk")
    metrics = [("test_accuracy", "accuracy"), ("test_macro_f1", "macro-F1"),
               ("test_off_by_one", "off-by-one acc"), ("test_qwk", "QWK")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
    for ax, (col, name) in zip(axes, metrics):
        ax.barh(d.label, d[col], color="#4C6EF5")
        ax.set_title(name, fontsize=9)
        ax.set_xlim(0, 1)
    fig.suptitle("Task A (6-class regime) on the held-out C$_2$H$_4$ fuel", fontsize=10)
    fig.savefig(path or FIGURES / "fig04_metrics_bar.png")
    plt.close(fig)


def fig_crit_pred_vs_exp(path=None):
    C = pd.read_csv(TABLES / "critical_sl_by_config.csv")
    keep = [c for c in C.config.unique()
            if c.startswith("A|physics|")
            and c.split("|")[2] not in ("majority", "SL_stump")]
    C = C[C.config.isin(keep)]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    lo, hi = 5, 45
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.fill_between([lo, hi], [lo - SL_STEP, hi - SL_STEP],
                    [lo + SL_STEP, hi + SL_STEP], color="k", alpha=.07,
                    label="$\\pm$ one 2.5 cm/s step")
    for cfg, g in C.groupby("config"):
        ax.plot(g.critical_SL_exp, g.critical_SL_pred_censored, "o", ms=7,
                alpha=.8, label=cfg.split("|")[2] + " (" + cfg.split("|")[3] + ")")
    ax.set_xlabel("experimental critical $S_L$ (cm/s)")
    ax.set_ylabel("predicted critical $S_L$ (cm/s)")
    ax.set_title("Held-out C$_2$H$_4$ blocks: predicted vs experimental\n"
                 "critical $S_L$ (Task A models)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.savefig(path or FIGURES / "fig06_crit_sl_pred_vs_exp.png")
    plt.close(fig)
