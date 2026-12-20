"""
Regenerate every figure and every explainability artefact from the results of
`run_experiments.py`. Models are refit here with the hyperparameters that LOGO
CV selected, so nothing is tuned a second time.

Run:  python src/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (FIGURES, TABLES, REGIME_ORDER, COARSE_NAMES, RANDOM_STATE,
                    IDX_TO_REGIME)
from features import load_raw, build_features, FEATURE_SETS
from splits import fuel_holdout
from models import model_zoo, make_pipeline, CriticalSLRule
from ordinal import OrdinalClassifier
from metrics import confusion, ordinal_metrics
from impute_ma import MarksteinImputer
import figures as F
import explain as E
from run_experiments import build_estimator, feature_set_for, TASKS

HELPER = ["gamma", "beta", "Le", "d_flame"]
ALL_COLS = sorted(set(sum(FEATURE_SETS.values(), [])) | set(HELPER))


def refit(res: pd.DataFrame, task: str, model: str, framing: str,
          feature_set: str, X_tr, y_tr):
    row = res[(res.task == task) & (res.model == model)
              & (res.framing == framing) & (res.feature_set == feature_set)]
    if row.empty:
        raise KeyError(f"no result row for {task}|{feature_set}|{model}|{framing}")
    params = json.loads(row.iloc[0]["params"])
    base_clf, _, scale, _ = model_zoo(6)[model]
    fs = feature_set_for(model, feature_set)
    est = build_estimator(model, base_clf, params, fs, scale, framing)
    est.fit(X_tr, y_tr)
    return est, params, fs


def main():
    df = build_features(load_raw())
    tr_i, te_i = fuel_holdout(df)
    df_tr = df.iloc[tr_i].reset_index(drop=True)
    df_te = df.iloc[te_i].reset_index(drop=True)
    X_tr, X_te = df_tr[ALL_COLS], df_te[ALL_COLS]
    res = pd.read_csv(TABLES / "metrics_all.csv")

    # ---------------- descriptive / physics figures ----------------
    F.fig_regime_map(df)
    F.fig_critical_sl_vs_Le()
    E.fig_ma_imputation(MarksteinImputer().fit(X_tr), X_tr,
                        FIGURES / "fig11_ma_imputation.png")
    F.fig_metrics_bar(res)
    F.fig_crit_pred_vs_exp()
    print("descriptive figures done")

    # ---------------- pick the LOGO-CV winners ----------------
    main_res = res[res.feature_set == "physics"]
    real = main_res[~main_res.model.isin(["majority", "SL_stump"])]
    winners = {}
    for t, col in [("A", "cv_qwk_mean"), ("B", "cv_macro_f1_mean"),
                   ("C", "cv_macro_f1_mean")]:
        r = real[real.task == t].sort_values(col, ascending=False).iloc[0]
        winners[t] = (r.model, r.framing)
        print(f"  Task {t} LOGO winner: {r.model} ({r.framing})  "
              f"cv={r[col]:.3f}  test_acc={r.test_accuracy:.3f}")
    json.dump({k: list(v) for k, v in winners.items()},
              open(TABLES / "logo_winners.json", "w"), indent=2)

    # ---------------- confusion matrices ----------------
    for t, labels, names in [("A", [1, 2, 3, 4, 5, 6], REGIME_ORDER),
                             ("B", [1, 2, 3], ["I-II", "III-IV", "V-VI"]),
                             ("C", [0, 1], ["< V", ">= V"])]:
        y_te = df_te[TASKS[t]["target"]].to_numpy()
        model, framing = winners[t]
        est, params, fs = refit(res, t, model, framing, "physics",
                                X_tr, df_tr[TASKS[t]["target"]].to_numpy())
        pred = est.predict(X_te)
        cm = confusion(y_te, pred, labels)
        m = ordinal_metrics(y_te, pred, ordinal=TASKS[t]["ordinal"])
        sub = ", ".join(f"{k}={v:.3f}" for k, v in m.items())
        F.fig_confusion(cm, f"Task {t}: {model} ({framing}) on held-out "
                            f"C$_2$H$_4$\n{sub}",
                        f"fig03_confusion_task{t}.png", labels=names)
    print("confusion matrices done")

    # ---------------- 1. decision tree rule set ----------------
    y_A_tr = df_tr.y_A.to_numpy()
    from sklearn.tree import DecisionTreeClassifier
    dt3 = make_pipeline(DecisionTreeClassifier(max_depth=3,
                                               class_weight="balanced",
                                               random_state=RANDOM_STATE),
                        "physics", scale=False).fit(X_tr, y_A_tr)
    E.tree_rules(dt3, FEATURE_SETS["physics"], FIGURES / "fig07_tree.png",
                 TABLES / "tree_rules.txt",
                 [f"Regime {r}" for r in REGIME_ORDER],
                 "Depth-3 decision tree, trained on CH$_4$ + C$_3$H$_8$ only")

    # depth-3 tree for the paper's own question (Task C) -- the readable rule
    dtC = make_pipeline(DecisionTreeClassifier(max_depth=3,
                                               class_weight="balanced",
                                               random_state=RANDOM_STATE),
                        "physics", scale=False).fit(X_tr, df_tr.y_C.to_numpy())
    E.tree_rules(dtC, FEATURE_SETS["physics"], FIGURES / "fig07b_tree_taskC.png",
                 TABLES / "tree_rules_taskC.txt", ["< V", ">= V"],
                 "Depth-3 tree for the paper's question: is regime $\\geq$ V?")
    print("tree rule sets done")

    # ---------------- 2. logistic coefficients ----------------
    lrC, _, fsC = refit(res, "C", "logistic", "plain", "physics",
                        X_tr, df_tr.y_C.to_numpy())
    E.logistic_coefficients(lrC, FEATURE_SETS[fsC],
                            FIGURES / "fig08_logreg_coefs.png",
                            TABLES / "logreg_coefficients_taskC.csv",
                            ["P(regime >= V)"])

    # ---------------- 3-5. random-forest explanations ----------------
    rf, _, fsRF = refit(res, "A", "random_forest", "plain", "physics",
                        X_tr, y_A_tr)
    E.shap_plots(rf, X_tr, FEATURE_SETS[fsRF], "fig09", REGIME_ORDER)

    qwk = lambda a, b: cohen_kappa_score(np.asarray(a, int), np.asarray(b, int),
                                         weights="quadratic")
    P = E.grouped_permutation_importance(
        rf, X_te, df_te.y_A.to_numpy(), FEATURE_SETS[fsRF], qwk,
        groups={"{Tb, sigma, gamma}": E.COLLINEAR_GROUP}, n_repeats=30,
        seed=RANDOM_STATE)
    P.to_csv(TABLES / "permutation_importance.csv", index=False)
    E.plot_permutation_importance(
        P, FIGURES / "fig10_perm_importance.png",
        "Permutation importance on held-out C$_2$H$_4$\n"
        "(collinear {$T_b$, $\\sigma$, $\\gamma$} permuted together)")

    fig6 = pd.read_csv(TABLES / "physics_baseline_blocks.csv")
    # Reference contexts for the PDP: two mixtures per experimental block, so
    # the averaged surface covers every diluent/phi combination evenly.
    df_ref = df.groupby(["fuel", "diluent", "phi"], group_keys=False).head(2)
    E.pdp_sl_le(rf, df_ref, ALL_COLS,
                FIGURES / "fig05_pdp_SL_Le.png", exp_points=fig6,
                title="Random forest: predicted regime over $(S_L, Le)$\n"
                      "(our model's version of Fig. 5; markers = experimental "
                      "critical $S_L$)")
    print("explainability done ->", FIGURES)


if __name__ == "__main__":
    main()
