"""
Decisive Task-A evaluation.

Task A (all six regimes) is the one place the two-parameter physics rule cannot
compete at all -- it answers only the binary "past critical S_L?" question. So
this is where ML has to earn its place.

Protocol, unchanged: score by LeaveOneGroupOut over the 8 training blocks,
select WITHOUT looking at the test fuel, then evaluate once. Selection uses the
top-k-by-CV vote justified by cv_diagnostic.py -- over 329 Task-C configs, LOGO
CV correlated with held-out performance at only rho = +0.26, and its argmax
scored BELOW its own top-5% cohort. Taking the maximum of a noisy statistic is
the mistake; averaging the top cohort is the fix.
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE as RS, TABLES
from features import load_raw, build_features
from splits import fuel_holdout
from metrics import (ordinal_metrics, critical_sl_table, critical_sl_summary,
                     confusion)
from ordinal import OrdinalClassifier
from ordinal_regression import OrdinalRegressor
from search_common import (ALL_COLS, FEATURE_VARIANTS, TASKS, get_data,
                           logo_evaluate, make_pipeline, save)

LABELS = [1, 2, 3, 4, 5, 6]


def candidates():
    """The ordinal-regression family the wide search identified, plus the
    incumbent classifier framings for contrast."""
    c = []
    for a in [0.1, 1.0, 10.0]:
        c.append((f"OrdReg[ridge a={a}]", lambda a=a: OrdinalRegressor(Ridge(alpha=a)), True))
    c.append(("OrdReg[bayesridge]", lambda: OrdinalRegressor(BayesianRidge()), True))
    for C in [1, 10]:
        c.append((f"OrdReg[svr C={C}]", lambda C=C: OrdinalRegressor(SVR(C=C, gamma="scale")), True))
    for d in [3, 6, None]:
        c.append((f"OrdReg[rf d={d}]", lambda d=d: OrdinalRegressor(
            RandomForestRegressor(n_estimators=200, max_depth=d, random_state=RS, n_jobs=1)), False))
        c.append((f"OrdReg[et d={d}]", lambda d=d: OrdinalRegressor(
            ExtraTreesRegressor(n_estimators=200, max_depth=d, random_state=RS, n_jobs=1)), False))
    for lr in [0.05, 0.1]:
        c.append((f"OrdReg[gbr lr={lr}]", lambda lr=lr: OrdinalRegressor(
            GradientBoostingRegressor(learning_rate=lr, max_depth=2,
                                      n_estimators=150, random_state=RS)), False))
    for d in [3, 4]:
        c.append((f"OrdClf[tree d={d}]", lambda d=d: OrdinalClassifier(
            DecisionTreeClassifier(max_depth=d, class_weight="balanced",
                                   random_state=RS)), False))
    return c


def vote_ordinal(preds):
    """Median across models -- the right average for an ORDERED label."""
    return np.rint(np.median(np.column_stack(preds), axis=1)).astype(int)


def main():
    t0 = time.time()
    d_tr, X_tr_only, y_tr_only = get_data("A")
    df = build_features(load_raw())
    tr, te = fuel_holdout(df)
    d, t = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    Xtr, Xte = d[ALL_COLS], t[ALL_COLS]
    ytr, yte = d.y_A.to_numpy(), t.y_A.to_numpy()

    rows = []
    for fname in ["physics", "physics+resid", "compact", "compact+resid"]:
        feats = FEATURE_VARIANTS[fname]
        for name, factory, scale in candidates():
            r = logo_evaluate(lambda: make_pipeline(factory(), feats, "A", scale=scale),
                              d_tr, X_tr_only, y_tr_only, "A")
            if r.get("ok"):
                rows.append(dict(model=name, features=fname, scale=scale, **r))
    R = pd.DataFrame(rows).sort_values("cv_mean", ascending=False)
    save("taskA_final", rows)
    print(f"scored {len(R)} configs in {time.time()-t0:.0f}s (LOGO CV only)\n")
    print(R.head(10)[["model", "features", "cv_mean", "cv_std"]].round(3).to_string(index=False))

    # ---- single test evaluation of the pre-declared selectors ----
    fac = {n: (f, s) for n, f, s in candidates()}
    out = []
    for k in [1, 3, 5, 9]:
        preds = []
        for row in R.head(k).itertuples(index=False):
            f, s = fac[row.model]
            est = make_pipeline(f(), FEATURE_VARIANTS[row.features], "A", scale=s)
            est.fit(Xtr, ytr)
            preds.append(est.predict(Xte))
        pred = preds[0] if k == 1 else vote_ordinal(preds)
        m = ordinal_metrics(yte, pred, labels=LABELS)
        cs = critical_sl_summary(critical_sl_table(t, pred))
        out.append({"selector": f"top-{k} by LOGO CV", **m, **cs})
        if k == 9:
            print("\nconfusion matrix, top-9 median vote:")
            print(confusion(yte, pred, LABELS).to_string())

    O = pd.DataFrame(out)
    O.to_csv(TABLES / "taskA_selectors.csv", index=False)
    print("\n=== SINGLE evaluation on the held-out C2H4 fuel ===")
    print(O[["selector", "accuracy", "macro_f1", "mae", "off_by_one", "qwk",
             "crit_SL_MAE", "n_blocks_censored"]].round(3).to_string(index=False))
    print("\nincumbent (decision_tree ordinal, previous pipeline): "
          "acc 0.477  QWK 0.825  MAE 0.61  crit-SL 1.88")


if __name__ == "__main__":
    main()
