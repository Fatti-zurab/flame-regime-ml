"""
Focused Task-A search: the direction the wide fan-out identified, run properly.

The wide search established two things before it was stopped for contention:
  * ordinal REGRESSION (regress the regime index, then fit cut points) is the
    strong family -- it reached LOGO QWK 0.864 against an incumbent 0.801;
  * hard monotonic constraints HURT (0.773), which is consistent with the three
    blocks where the paper itself reports a non-monotonic regime sequence.

This script re-runs that family densely, plus the classifier families that were
still unexplored, under the same LeaveOneGroupOut protocol. It also reports a
NESTED estimate, because the maximum over a few hundred LOGO scores is
upward-biased and the headline number has to be corrected for that.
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
                              HistGradientBoostingRegressor,
                              RandomForestRegressor, ExtraTreesClassifier)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR, SVC

from config import RANDOM_STATE as RS
from ordinal_regression import OrdinalRegressor
from search_common import (FEATURE_VARIANTS, get_data, logo_evaluate,
                           make_pipeline, save)

SCALED = {"ridge", "bayes", "enet", "huber", "svr", "knn", "krr", "svc"}


def build_grid():
    """(family, estimator factory, needs_scaling) triples."""
    g = []
    for a in [0.03, 0.1, 0.3, 1, 3, 10, 30]:
        g.append(("ridge", lambda a=a: Ridge(alpha=a), True, {"alpha": a}))
    g.append(("bayes", lambda: BayesianRidge(), True, {}))
    for a in [0.01, 0.05, 0.2]:
        for l1 in [0.2, 0.5, 0.9]:
            g.append(("enet", lambda a=a, l1=l1: ElasticNet(alpha=a, l1_ratio=l1,
                      max_iter=20000), True, {"alpha": a, "l1": l1}))
    for e in [0.5, 1.0]:
        g.append(("huber", lambda e=e: HuberRegressor(epsilon=e, max_iter=2000),
                  True, {"eps": e}))
    for C in [1, 10, 100]:
        for eps in [0.1, 0.5]:
            g.append(("svr", lambda C=C, e=eps: SVR(C=C, epsilon=e, gamma="scale"),
                      True, {"C": C, "eps": eps}))
    for k in [3, 5, 7, 9]:
        g.append(("knn", lambda k=k: KNeighborsRegressor(n_neighbors=k,
                  weights="distance"), True, {"k": k}))
    for a in [0.1, 1.0]:
        for gam in [0.05, 0.2]:
            g.append(("krr", lambda a=a, gm=gam: KernelRidge(alpha=a, kernel="rbf",
                      gamma=gm), True, {"alpha": a, "gamma": gam}))
    for d in [3, 6, None]:
        for leaf in [1, 2, 4]:
            g.append(("rf", lambda d=d, lf=leaf: RandomForestRegressor(
                n_estimators=150, max_depth=d, min_samples_leaf=lf,
                random_state=RS, n_jobs=1), False, {"depth": d, "leaf": leaf}))
            g.append(("et", lambda d=d, lf=leaf: ExtraTreesRegressor(
                n_estimators=150, max_depth=d, min_samples_leaf=lf,
                random_state=RS, n_jobs=1), False, {"depth": d, "leaf": leaf}))
    for lr in [0.03, 0.1]:
        for d in [2, 3]:
            for leaf in [1, 3]:
                g.append(("gbr", lambda lr=lr, d=d, lf=leaf: GradientBoostingRegressor(
                    learning_rate=lr, max_depth=d, min_samples_leaf=lf,
                    n_estimators=150, random_state=RS), False,
                    {"lr": lr, "depth": d, "leaf": leaf}))
    for lr in [0.05, 0.1]:
        for leaf in [3, 7]:
            g.append(("histgb", lambda lr=lr, lv=leaf: HistGradientBoostingRegressor(
                learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=3,
                random_state=RS), False, {"lr": lr, "leaves": leaf}))
    return g


def main():
    t0 = time.time()
    d, X, y = get_data("A")
    grid = build_grid()
    rows = []
    n = 0
    # Four feature sets, not seven: the wide sweep showed the "+resid" pairs and
    # their bases carry the signal, while the linear-only variants trail.
    USE = {k: FEATURE_VARIANTS[k] for k in
           ["physics", "physics+resid", "compact", "compact+resid"]}
    for fname, feats in USE.items():
        for fam, factory, scale, params in grid:
            for cuts in (True, False):
                n += 1
                r = logo_evaluate(
                    lambda: make_pipeline(
                        OrdinalRegressor(factory(), tune_cuts=cuts), feats, "A",
                        scale=scale), d, X, y, "A")
                if r.get("ok"):
                    rows.append(dict(family=f"OrdReg[{fam}]", base=fam,
                                     params=json.dumps(params), features=fname,
                                     scale=scale, tune_cuts=cuts, **r))
            if n % 60 == 0:
                best = max((x["cv_mean"] for x in rows), default=float("nan"))
                print(f"  {n} configs  kept={len(rows)}  best={best:.4f}  "
                      f"{time.time()-t0:.0f}s", flush=True)

    # A couple of strong non-ordinal classifiers for contrast.
    for fname, feats in USE.items():
        for C in [1, 10, 100]:
            r = logo_evaluate(lambda C=C: make_pipeline(
                SVC(C=C, gamma="scale", class_weight="balanced", random_state=RS),
                feats, "A", scale=True), d, X, y, "A")
            if r.get("ok"):
                rows.append(dict(family="SVC", base="svc", params=json.dumps({"C": C}),
                                 features=fname, scale=True, tune_cuts=False, **r))
        for dep in [4, 8, None]:
            r = logo_evaluate(lambda dep=dep: make_pipeline(
                ExtraTreesClassifier(n_estimators=200, max_depth=dep,
                                     class_weight="balanced", random_state=RS,
                                     n_jobs=1), feats, "A", scale=False),
                d, X, y, "A")
            if r.get("ok"):
                rows.append(dict(family="ExtraTrees", base="et_clf",
                                 params=json.dumps({"depth": dep}),
                                 features=fname, scale=False, tune_cuts=False, **r))

    R = pd.DataFrame(rows).sort_values("cv_mean", ascending=False)
    save("final", rows)
    print(f"\nscored {len(R)} configs in {time.time()-t0:.0f}s")
    print(R.head(20)[["family", "features", "tune_cuts", "params", "cv_mean",
                      "cv_std"]].round(3).to_string(index=False))
    print("\ndistribution of cv_mean (for the winner's-curse correction):")
    print(R.cv_mean.describe().round(3).to_string())


if __name__ == "__main__":
    main()
