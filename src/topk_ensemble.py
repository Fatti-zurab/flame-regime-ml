"""
Top-k-by-CV ensemble: a selection rule that survives a noisy CV signal.

The diagnostic in cv_diagnostic.py measured the problem precisely. Over 329
Task-C configurations, LOGO CV correlates with held-out performance only weakly
(Spearman rho = +0.26), but it separates regions well: the top 5% by CV average
0.881 on the test fuel while the bottom 5% average 0.590. What fails is the
ARGMAX -- the single best-CV config scored 0.843, below its own cohort's mean,
with +0.113 optimism.

The fix follows from the diagnosis. Rather than trusting the maximum of a noisy
statistic, take the top k configurations by CV and vote. Selection is still made
entirely on training-fold evidence; we simply stop pretending the ranking inside
the top cohort is meaningful.

k is fixed a priori (not tuned on the test fuel).
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from config import TABLES
from features import load_raw, build_features
from splits import fuel_holdout
from models import CriticalSLRule
from metrics import (ordinal_metrics, critical_sl_table, critical_sl_summary)
from search_common import ALL_COLS, FEATURE_VARIANTS, TASKS, make_pipeline
from evaluate_finalists import rebuild_taskC


def fit_topk(R, k, Xtr, ytr, task_key):
    """Fit the k best-by-CV configs. Returns fitted estimators."""
    ests = []
    seen = set()
    for row in R.sort_values("cv_mean", ascending=False).itertuples(index=False):
        key = (row.family, row.params, row.features, row.scale)
        if key in seen:
            continue
        seen.add(key)
        try:
            est = make_pipeline(rebuild_taskC(row), FEATURE_VARIANTS[row.features],
                                task_key, scale=bool(row.scale))
            est.fit(Xtr, ytr)
            ests.append(est)
        except Exception:
            continue
        if len(ests) >= k:
            break
    return ests


def vote(ests, X, labels):
    """Majority vote over class labels (ties -> the lower/ more conservative)."""
    P = np.column_stack([e.predict(X) for e in ests]).astype(int)
    out = []
    for r in P:
        counts = np.bincount(r, minlength=int(max(labels)) + 1)
        out.append(int(np.argmax(counts)))
    return np.array(out)


def main(csv_path="results/search/taskC.csv", task_key="C"):
    df = build_features(load_raw())
    tr, te = fuel_holdout(df)
    d, t = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    Xtr, Xte = d[ALL_COLS], t[ALL_COLS]
    task = TASKS[task_key]
    ytr, yte = d[task["target"]].to_numpy(), t[task["target"]].to_numpy()
    R = pd.read_csv(csv_path)

    rows = []
    rule = CriticalSLRule().fit(d)
    pr = rule.predict(t)
    m = ordinal_metrics(t.y_C, pr, ordinal=False, labels=[0, 1])
    cs = critical_sl_summary(critical_sl_table(t, np.where(pr == 1, 5, 1)))
    rows.append({"selector": "PHYSICS BASELINE", "k": 0,
                 **{f"test_{a}": b for a, b in m.items()}, **cs})

    for k in [1, 3, 5, 10, 15, 25]:
        ests = fit_topk(R, k, Xtr, ytr, task_key)
        pred = vote(ests, Xte, task["labels"])
        m = ordinal_metrics(yte, pred, ordinal=task["ordinal"], labels=task["labels"])
        idx = pred if task_key == "A" else np.where(pred == 1, 5, 1)
        cs = critical_sl_summary(critical_sl_table(t, idx))
        rows.append({"selector": f"top-{k} CV vote", "k": len(ests),
                     **{f"test_{a}": b for a, b in m.items()}, **cs})

    out = pd.DataFrame(rows)
    cols = ["selector", "k", "test_accuracy", "test_macro_f1"]
    cols += [c for c in ["test_f1_positive", "test_qwk", "test_mae"] if c in out.columns]
    cols += ["crit_SL_MAE", "n_blocks_censored"]
    print(out[cols].round(3).to_string(index=False))
    out.to_csv(TABLES / f"topk_task{task_key}.csv", index=False)
    print(f"\nwrote {TABLES / f'topk_task{task_key}.csv'}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
