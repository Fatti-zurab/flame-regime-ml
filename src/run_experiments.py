"""
Orchestrator. One loop over (task, feature-set, model, framing).

Protocol, enforced here and nowhere else:
  * All hyperparameter selection uses LeaveOneGroupOut over the 8 TRAINING
    blocks (CH4 + C3H8).
  * The C2H4 test set is scored exactly once per configuration, after the
    winner is refit on the full training set.
  * Every fit goes through a Pipeline whose first step is the Markstein
    imputer, so imputation is re-learned inside each fold.

Run:  python src/run_experiments.py [--fast]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (RANDOM_STATE, TABLES, RESULTS, REGIME_ORDER, IDX_TO_REGIME,
                    COARSE_NAMES)
from features import load_raw, build_features, FEATURE_SETS
from splits import fuel_holdout, block_groups, logo_splits, describe_split
from models import model_zoo, make_pipeline, CriticalSLRule
from ordinal import OrdinalClassifier
from metrics import (ordinal_metrics, confusion, critical_sl_table,
                     critical_sl_summary)

# Filter by category rather than blanket-ignoring: a blanket filter would hide
# a genuine convergence failure if the grid or the data changed. Convergence is
# separately asserted in tests/test_models_metrics.py.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_JOBS = 4

TASKS = {
    "A": dict(target="y_A", labels=[1, 2, 3, 4, 5, 6], ordinal=True,
              select_on="qwk", name="6-class regime (I-VI)"),
    "B": dict(target="y_B", labels=[1, 2, 3], ordinal=True,
              select_on="macro_f1", name="3-class coarse"),
    "C": dict(target="y_C", labels=[0, 1], ordinal=False,
              select_on="macro_f1", name="binary regime >= V"),
}

# Models that get the de-collinearised feature list when asked for "physics".
LINEAR_MODELS = {"logistic"}


def feature_set_for(model_name: str, requested: str) -> str:
    if model_name in LINEAR_MODELS and requested == "physics":
        return "physics_linear"
    if model_name == "SL_stump":
        return "SL_only"
    if model_name == "majority":
        return "SL_only"
    return requested


def build_estimator(model_name, base_clf, params, feature_set, scale, framing):
    clf = clone(base_clf).set_params(**{k.split("clf__")[1]: v
                                        for k, v in params.items()})
    if framing == "ordinal":
        clf = OrdinalClassifier(base_estimator=clf)
    return make_pipeline(clf, feature_set, scale)


def logo_score(df_tr, X_tr, y_tr, model_name, base_clf, params, feature_set,
               scale, framing, task):
    """Mean +/- std of the selection metric across the 8 LOGO folds."""
    scores, per_fold = [], []
    for fit_i, val_i in logo_splits(df_tr):
        if len(np.unique(y_tr[fit_i])) < 2:
            continue
        est = build_estimator(model_name, base_clf, params, feature_set, scale,
                              framing)
        est.fit(X_tr.iloc[fit_i], y_tr[fit_i])
        pred = est.predict(X_tr.iloc[val_i])
        m = ordinal_metrics(y_tr[val_i], pred, ordinal=task["ordinal"],
                            labels=task["labels"])
        scores.append(m[task["select_on"]])
        per_fold.append(m)
    if not scores:
        return -np.inf, np.nan, []
    return float(np.mean(scores)), float(np.std(scores)), per_fold


def run(fast: bool = False):
    t0 = time.time()
    raw = load_raw()
    df = build_features(raw)
    tr_i, te_i = fuel_holdout(df)
    df_tr, df_te = df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)
    print(describe_split(df).to_string(), "\n")

    # Full engineered frame handed to every pipeline; the selector picks columns.
    helper = ["gamma", "beta", "Le", "d_flame"]
    all_cols = sorted(set(sum(FEATURE_SETS.values(), [])) | set(helper))
    X_tr, X_te = df_tr[all_cols], df_te[all_cols]

    # ------------------------------------------------------------------
    # Model 0: the physics baseline (block-level, Task C only)
    # ------------------------------------------------------------------
    rule = CriticalSLRule().fit(df_tr)
    crit_rule = critical_sl_table(df_te, np.where(rule.predict(df_te) == 1, 5, 1))
    baseline_info = {
        "formula": rule.formula(),
        "intercept": rule.intercept_, "coef": rule.coef_, "r2_train_blocks": rule.r2_,
        "train_blocks": rule.blocks_.round(3).to_dict("records"),
        "test_block_predictions": crit_rule.round(3).to_dict("records"),
        "test_crit_SL_MAE": float(crit_rule.abs_error_censored.mean()),
        "task_C_test": ordinal_metrics(df_te.y_C, rule.predict(df_te),
                                       ordinal=False, labels=[0, 1]),
    }
    # Predicted vs experimental critical SL for ALL 12 blocks (our Fig. 6)
    fig6 = []
    for _, g in df.groupby(["fuel", "diluent", "phi"]):
        hit = g.y_A >= 5
        fig6.append({"fuel": g.fuel.iloc[0], "diluent": g.diluent.iloc[0],
                     "phi": float(g.phi.iloc[0]), "Le": float(g.Le.mean()),
                     "split": g.split.iloc[0],
                     "crit_exp": float(g.SL[hit].min()) if hit.any() else np.nan,
                     "crit_rule": float(rule.predict_critical_sl(g.head(1))[0])})
    pd.DataFrame(fig6).to_csv(TABLES / "physics_baseline_blocks.csv", index=False)
    (TABLES / "physics_baseline.json").write_text(json.dumps(baseline_info, indent=2))
    print("Model 0 (physics baseline):", rule.formula())
    print(f"  held-out C2H4 critical-SL MAE = "
          f"{baseline_info['test_crit_SL_MAE']:.2f} cm/s\n")

    # Markstein imputation quality, fit on training fuels only
    from impute_ma import MarksteinImputer
    imp = MarksteinImputer().fit(X_tr)
    (TABLES / "ma_imputation.json").write_text(json.dumps(
        {"n_known_train": imp.n_known_, "r2": imp.r2_,
         "intercept": imp.intercept_, "coef": imp.coef_}, indent=2))
    print(f"Markstein imputer (Eq. 7 form): R^2 = {imp.r2_:.3f} "
          f"on {imp.n_known_} training rows with Ma\n")

    # ------------------------------------------------------------------
    # Main sweep
    # ------------------------------------------------------------------
    rows, preds_store, conf_store, crit_store, folds_store = [], {}, {}, [], []

    feature_sets_main = ["physics"]
    feature_sets_abl = ["physics", "physics_no_Ma", "physics_plus_composition",
                        "SL_only"]

    for task_key, task in TASKS.items():
        y_tr = df_tr[task["target"]].to_numpy()
        y_te = df_te[task["target"]].to_numpy()
        zoo = model_zoo(len(task["labels"]))

        for model_name, (base_clf, grid, scale, ord_ok) in zoo.items():
            framings = ["plain"]
            if ord_ok and task["ordinal"] and len(task["labels"]) > 2:
                framings.append("ordinal")
            # The feature-set ablation is a Task-A question; running it on B
            # and C would multiply the sweep without adding a finding.
            fsets = feature_sets_abl if (task_key == "A" and model_name in (
                "decision_tree", "logistic", "random_forest", "mlp")
                ) else feature_sets_main
            if fast:
                fsets = feature_sets_main
            for requested in fsets:
                fs = feature_set_for(model_name, requested)
                for framing in framings:
                    param_list = list(ParameterGrid(grid)) or [{}]
                    if fast and len(param_list) > 4:
                        param_list = param_list[:4]
                    scored = Parallel(n_jobs=N_JOBS)(
                        delayed(logo_score)(df_tr, X_tr, y_tr, model_name,
                                            base_clf, params, fs, scale,
                                            framing, task)
                        for params in param_list)
                    # One-standard-error rule. With 8 noisy folds and a dozen
                    # grid points, bare argmax is winner's curse: it reports the
                    # luckiest fold split, not the best model. Take the best
                    # mean, then fall back to the FIRST (simplest -- ParameterGrid
                    # varies the alphabetically-first key slowest, so shallower
                    # depths and smaller capacities come first) configuration
                    # whose mean is within one fold standard error of it.
                    means = np.array([s[0] for s in scored], dtype=float)
                    means = np.where(np.isfinite(means), means, -np.inf)
                    top = int(np.argmax(means))
                    n_f = max(len(scored[top][2]), 1)
                    se = scored[top][1] / np.sqrt(n_f)
                    within = np.flatnonzero(means >= means[top] - se)
                    best_i = int(within[0]) if len(within) else top
                    cv_mu, cv_sd, per_fold = scored[best_i]
                    params = param_list[best_i]

                    est = build_estimator(model_name, base_clf, params, fs, scale,
                                          framing)
                    est.fit(X_tr, y_tr)
                    pred_te = est.predict(X_te)
                    m_te = ordinal_metrics(y_te, pred_te, ordinal=task["ordinal"],
                                           labels=task["labels"])
                    pred_tr = est.predict(X_tr)
                    m_tr = ordinal_metrics(y_tr, pred_tr, ordinal=task["ordinal"],
                                           labels=task["labels"])

                    tag = f"{task_key}|{requested}|{model_name}|{framing}"
                    row = {"task": task_key, "task_name": task["name"],
                           "feature_set": requested, "model": model_name,
                           "framing": framing, "params": json.dumps(params),
                           f"cv_{task['select_on']}_mean": cv_mu,
                           f"cv_{task['select_on']}_std": cv_sd,
                           "n_cv_folds": len(per_fold)}
                    row.update({f"train_{k}": v for k, v in m_tr.items()})
                    row.update({f"test_{k}": v for k, v in m_te.items()})

                    # critical-SL metric: available whenever we can map the
                    # prediction onto "regime >= V"
                    if task_key in ("A", "C"):
                        pidx = pred_te if task_key == "A" else np.where(pred_te == 1, 5, 1)
                        ct = critical_sl_table(df_te, pidx)
                        row.update(critical_sl_summary(ct))
                        ct.insert(0, "config", tag)
                        crit_store.append(ct)
                    rows.append(row)
                    preds_store[tag] = pred_te
                    conf_store[tag] = confusion(y_te, pred_te, task["labels"])
                    for i, pf in enumerate(per_fold):
                        folds_store.append({"config": tag, "fold": i, **pf})
                    print(f"  {tag:<58s} cv={cv_mu:.3f}+/-{cv_sd:.3f}  "
                          f"test_acc={m_te['accuracy']:.3f}"
                          + (f"  QWK={m_te['qwk']:.3f}" if task["ordinal"] else ""))

    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "metrics_all.csv", index=False)
    res[res.feature_set == "physics"].to_csv(TABLES / "metrics_main.csv", index=False)
    pd.DataFrame(folds_store).to_csv(TABLES / "logo_folds.csv", index=False)
    pd.concat(crit_store, ignore_index=True).to_csv(
        TABLES / "critical_sl_by_config.csv", index=False)

    # test-set predictions, one column per configuration
    P = df_te[["mixture_id", "fuel", "diluent", "phi", "SL", "Le", "regime",
               "y_A", "y_B", "y_C"]].copy()
    for tag, p in preds_store.items():
        P[tag] = p
    P.to_csv(TABLES / "test_predictions.csv", index=False)

    with open(TABLES / "confusion_matrices.txt", "w") as fh:
        for tag, cm in conf_store.items():
            fh.write(f"### {tag}\n{cm.to_string()}\n\n")

    print(f"\nDone in {time.time()-t0:.1f}s -> {TABLES}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="truncate grids (smoke test)")
    run(**vars(ap.parse_args()))
