"""
Shared harness for the wide model search. Every explorer imports this so all
results are produced under one identical protocol.

PROTOCOL (non-negotiable):
  * Score by LeaveOneGroupOut over the 8 TRAINING blocks (CH4 + C3H8) only.
  * The C2H4 test set is NEVER touched here. Finalists are scored on it once,
    centrally, after the search closes.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from config import RANDOM_STATE, ROOT
from features import load_raw, build_features, FEATURE_SETS
from splits import fuel_holdout, logo_splits
from models import ColumnSelector
from impute_ma import MarksteinImputer
from physics_features import PhysicsResidual, threshold_for
from metrics import ordinal_metrics

SEARCH_DIR = ROOT / "results" / "search"
SEARCH_DIR.mkdir(parents=True, exist_ok=True)

HELPER = ["gamma", "beta", "Le", "d_flame"]
ALL_COLS = sorted(set(sum(FEATURE_SETS.values(), [])) | set(HELPER))
PHYS_EXTRA = ["sl_residual", "sl_ratio", "sl_crit_pred"]

TASKS = {
    "A": dict(target="y_A", labels=[1, 2, 3, 4, 5, 6], ordinal=True, metric="qwk"),
    "B": dict(target="y_B", labels=[1, 2, 3], ordinal=True, metric="macro_f1"),
    "C": dict(target="y_C", labels=[0, 1], ordinal=False, metric="macro_f1"),
}

FEATURE_VARIANTS = {
    "physics": FEATURE_SETS["physics"],
    "physics+resid": FEATURE_SETS["physics"] + PHYS_EXTRA,
    "linear": FEATURE_SETS["physics_linear"],
    "linear+resid": FEATURE_SETS["physics_linear"] + PHYS_EXTRA,
    "compact": ["SL", "Le", "beta", "sigma", "is_CO2", "phi", "beta_Le"],
    "compact+resid": ["SL", "Le", "beta", "sigma", "is_CO2", "phi", "beta_Le"] + PHYS_EXTRA,
    "resid_only": ["sl_residual", "sl_ratio", "Le", "SL", "is_CO2"],
}


def get_data(task_key: str = "A"):
    """Return (df_train, X_train, y_train). Test data is deliberately absent."""
    df = build_features(load_raw())
    tr, _ = fuel_holdout(df)
    d = df.iloc[tr].reset_index(drop=True)
    return d, d[ALL_COLS], d[TASKS[task_key]["target"]].to_numpy()


def make_pipeline(clf, features, task_key="A", scale=False, use_physics=True):
    steps = [("ma", MarksteinImputer())]
    if use_physics:
        steps.append(("phys", PhysicsResidual(threshold=threshold_for(task_key))))
    steps.append(("sel", ColumnSelector(features)))
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def logo_evaluate(make_pipe, d, X, y, task_key="A"):
    """Mean/std of the task metric across the 8 LOGO folds. Returns dict."""
    task = TASKS[task_key]
    scores, per = [], []
    for fit_i, val_i in logo_splits(d):
        if len(np.unique(y[fit_i])) < 2:
            continue
        est = make_pipe()
        try:
            est.fit(X.iloc[fit_i], y[fit_i])
            pred = est.predict(X.iloc[val_i])
        except Exception as exc:            # a bad config must not kill the sweep
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        m = ordinal_metrics(y[val_i], pred, ordinal=task["ordinal"],
                            labels=task["labels"])
        scores.append(m[task["metric"]])
        per.append(m)
    if not scores:
        return {"ok": False, "error": "no usable folds"}
    out = {"ok": True, "cv_mean": float(np.mean(scores)),
           "cv_std": float(np.std(scores)), "n_folds": len(scores)}
    for k in per[0]:
        out[f"cv_{k}"] = float(np.mean([p[k] for p in per]))
    return out


def save(name: str, rows: list[dict]) -> Path:
    df = pd.DataFrame(rows)
    path = SEARCH_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path
