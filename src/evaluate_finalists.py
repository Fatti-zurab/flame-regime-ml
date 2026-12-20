"""
THE SINGLE TEST EVALUATION.

Selection happened entirely on LeaveOneGroupOut over the 8 training blocks, in
search_taskC.py / search_final.py. This script takes the LOGO winners, refits
them on the full 93 training rows, and scores them on the 44 held-out C2H4 rows
exactly once -- alongside the physics baseline they have to beat.

Run:  python src/evaluate_finalists.py <search_csv> <task_key>
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE as RS, TABLES
from features import load_raw, build_features
from splits import fuel_holdout
from models import CriticalSLRule
from metrics import (ordinal_metrics, critical_sl_table, critical_sl_summary,
                     confusion)
from search_common import ALL_COLS, FEATURE_VARIANTS, TASKS, make_pipeline


def rebuild_taskC(row):
    p = json.loads(row.params)
    fam = row.family
    if fam == "tree":
        return DecisionTreeClassifier(max_depth=p["depth"], min_samples_leaf=p["leaf"],
                                      class_weight="balanced", random_state=RS)
    if fam == "logreg":
        return LogisticRegression(C=p["C"], max_iter=5000,
                                  class_weight="balanced", random_state=RS)
    if fam == "svc_rbf":
        return SVC(C=p["C"], gamma="scale", class_weight="balanced", random_state=RS)
    if fam == "svc_lin":
        return SVC(C=p["C"], kernel="linear", class_weight="balanced", random_state=RS)
    if fam == "knn":
        return KNeighborsClassifier(n_neighbors=p["k"], weights="distance")
    if fam == "rf":
        return RandomForestClassifier(n_estimators=200, max_depth=p["depth"],
                                      class_weight="balanced_subsample",
                                      random_state=RS, n_jobs=1)
    if fam == "et":
        return ExtraTreesClassifier(n_estimators=200, max_depth=p["depth"],
                                    class_weight="balanced", random_state=RS, n_jobs=1)
    if fam == "histgb":
        return HistGradientBoostingClassifier(learning_rate=p["lr"],
                                              max_leaf_nodes=p["leaf"],
                                              min_samples_leaf=5, random_state=RS)
    if fam == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise KeyError(fam)


def main(csv_path, task_key, top_n=5):
    df = build_features(load_raw())
    tr, te = fuel_holdout(df)
    d, t = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    Xtr, Xte = d[ALL_COLS], t[ALL_COLS]
    task = TASKS[task_key]
    ytr, yte = d[task["target"]].to_numpy(), t[task["target"]].to_numpy()

    R = pd.read_csv(csv_path).sort_values("cv_mean", ascending=False)
    print(f"{len(R)} configs searched; evaluating the top {top_n} by LOGO CV\n")

    rows = []
    # The control every ML model has to beat.
    rule = CriticalSLRule().fit(d)
    pr = rule.predict(t)
    m = ordinal_metrics(t.y_C, pr, ordinal=False, labels=[0, 1])
    ct = critical_sl_table(t, np.where(pr == 1, 5, 1))
    rows.append({"rank": "-", "model": "PHYSICS BASELINE (2-param rule)",
                 "features": "Le, is_CO2", "cv_mean": np.nan, "cv_std": np.nan,
                 **{f"test_{k}": v for k, v in m.items()},
                 **critical_sl_summary(ct)})

    seen = set()
    for i, row in enumerate(R.itertuples(index=False)):
        key = (row.family, row.params, row.features)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > top_n:
            break
        clf = rebuild_taskC(row)
        est = make_pipeline(clf, FEATURE_VARIANTS[row.features], task_key,
                            scale=bool(row.scale))
        est.fit(Xtr, ytr)
        pred = est.predict(Xte)
        m = ordinal_metrics(yte, pred, ordinal=task["ordinal"], labels=task["labels"])
        idx = pred if task_key == "A" else np.where(pred == 1, 5, 1)
        cs = critical_sl_summary(critical_sl_table(t, idx))
        rows.append({"rank": len(seen), "model": f"{row.family} {row.params}",
                     "features": row.features, "cv_mean": row.cv_mean,
                     "cv_std": row.cv_std,
                     **{f"test_{k}": v for k, v in m.items()}, **cs})

    out = pd.DataFrame(rows)
    cols = ["rank", "model", "features", "cv_mean", "cv_std", "test_accuracy",
            "test_macro_f1"]
    cols += [c for c in ["test_f1_positive", "test_qwk", "test_mae",
                         "test_off_by_one"] if c in out.columns]
    cols += ["crit_SL_MAE", "n_blocks_censored"]
    print(out[cols].round(3).to_string(index=False))
    out.to_csv(TABLES / f"finalists_task{task_key}.csv", index=False)
    print(f"\nwrote {TABLES / f'finalists_task{task_key}.csv'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
