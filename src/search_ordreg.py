"""
Wide search over ORDINAL REGRESSION configurations for task A (6 ordered
regimes), scored by LeaveOneGroupOut over the 8 training blocks.

Protocol: every configuration is scored ONLY through search_common.logo_evaluate.
The C2H4 test set is never touched.  All estimators run with n_jobs=1.

Usage:  .venv/bin/python src/search_ordreg.py [--limit N]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (BayesianRidge, ElasticNet, HuberRegressor,
                                  Lasso, Ridge)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

from config import RANDOM_STATE
from ordinal_regression import OrdinalRegressor
from search_common import (FEATURE_VARIANTS, get_data, logo_evaluate,
                           make_pipeline, save)

RS = RANDOM_STATE
TASK = "A"


class PLSReg(PLSRegression):
    """PLSRegression that predicts a flat 1-D vector (sklearn returns (n,1))."""

    def predict(self, X, **kw):
        return np.asarray(super().predict(X)).ravel()


def base_grid():
    """(family, base_name, params_dict, estimator_factory, wants_scaling)."""
    G = []

    def add(fam, base, params, factory, scale):
        G.append((fam, base, params, factory, scale))

    # ---------------- linear ----------------
    for a in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
        add("linear", "Ridge", {"alpha": a},
            lambda a=a: Ridge(alpha=a, random_state=RS), True)
    for a in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        add("linear", "Lasso", {"alpha": a},
            lambda a=a: Lasso(alpha=a, max_iter=20000, random_state=RS), True)
    for a in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        for l1 in [0.15, 0.5, 0.85]:
            add("linear", "ElasticNet", {"alpha": a, "l1_ratio": l1},
                lambda a=a, l1=l1: ElasticNet(alpha=a, l1_ratio=l1,
                                              max_iter=20000, random_state=RS), True)
    add("linear", "BayesianRidge", {}, lambda: BayesianRidge(), True)
    add("linear", "BayesianRidge", {"lambda_1": 1e-3, "alpha_1": 1e-3},
        lambda: BayesianRidge(lambda_1=1e-3, alpha_1=1e-3), True)
    for eps in [1.1, 1.35, 1.75, 2.5]:
        for a in [0.0001, 0.01, 1.0]:
            add("linear", "HuberRegressor", {"epsilon": eps, "alpha": a},
                lambda eps=eps, a=a: HuberRegressor(epsilon=eps, alpha=a,
                                                    max_iter=2000), True)
    for nc in [2, 3, 4, 5, 6]:
        add("linear", "PLSRegression", {"n_components": nc},
            lambda nc=nc: PLSReg(n_components=nc), True)

    # ---------------- kernel / distance ----------------
    for C in [0.1, 1.0, 10.0, 100.0]:
        for eps in [0.05, 0.1, 0.3]:
            add("kernel", "SVR-linear", {"C": C, "epsilon": eps, "kernel": "linear"},
                lambda C=C, eps=eps: SVR(kernel="linear", C=C, epsilon=eps,
                                         max_iter=200000), True)
    for C in [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
        for g in ["scale", 0.03, 0.1, 0.3, 1.0]:
            for eps in [0.1, 0.3]:
                add("kernel", "SVR-rbf",
                    {"C": C, "gamma": g, "epsilon": eps, "kernel": "rbf"},
                    lambda C=C, g=g, eps=eps: SVR(kernel="rbf", C=C, gamma=g,
                                                  epsilon=eps), True)
    for a in [0.01, 0.1, 1.0, 10.0]:
        for g in [0.03, 0.1, 0.3, 1.0]:
            add("kernel", "KernelRidge-rbf", {"alpha": a, "gamma": g, "kernel": "rbf"},
                lambda a=a, g=g: KernelRidge(alpha=a, gamma=g, kernel="rbf"), True)
        add("kernel", "KernelRidge-linear", {"alpha": a, "kernel": "linear"},
            lambda a=a: KernelRidge(alpha=a, kernel="linear"), True)
        for d in [2, 3]:
            add("kernel", "KernelRidge-poly", {"alpha": a, "degree": d, "kernel": "poly"},
                lambda a=a, d=d: KernelRidge(alpha=a, degree=d, kernel="poly",
                                             gamma=0.1, coef0=1.0), True)
    for k in [3, 5, 7, 9]:
        for w in ["uniform", "distance"]:
            for p in [1, 2]:
                add("knn", "KNeighborsRegressor", {"n_neighbors": k, "weights": w, "p": p},
                    lambda k=k, w=w, p=p: KNeighborsRegressor(
                        n_neighbors=k, weights=w, p=p, n_jobs=1), True)

    # ---------------- gaussian process ----------------
    for nu in [1.5, 2.5]:
        for ls in [1.0, 3.0]:
            add("gp", f"GP-Matern{nu}", {"nu": nu, "length_scale": ls, "alpha": 1e-2},
                lambda nu=nu, ls=ls: GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0) * Matern(length_scale=ls, nu=nu)
                    + WhiteKernel(0.1),
                    alpha=1e-2, normalize_y=True, random_state=RS), True)
    for ls in [1.0, 3.0, 10.0]:
        add("gp", "GP-RBF", {"length_scale": ls, "alpha": 1e-2},
            lambda ls=ls: GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * RBF(length_scale=ls) + WhiteKernel(0.1),
                alpha=1e-2, normalize_y=True, random_state=RS), True)

    # ---------------- trees ----------------
    for n in [400]:
        for md in [None, 4, 8]:
            for mf in [0.5, 1.0, "sqrt"]:
                add("tree", "RandomForestRegressor",
                    {"n_estimators": n, "max_depth": md, "max_features": mf},
                    lambda n=n, md=md, mf=mf: RandomForestRegressor(
                        n_estimators=n, max_depth=md, max_features=mf,
                        min_samples_leaf=1, random_state=RS, n_jobs=1), False)
                add("tree", "ExtraTreesRegressor",
                    {"n_estimators": n, "max_depth": md, "max_features": mf},
                    lambda n=n, md=md, mf=mf: ExtraTreesRegressor(
                        n_estimators=n, max_depth=md, max_features=mf,
                        min_samples_leaf=1, random_state=RS, n_jobs=1), False)
    for n in [200, 500]:
        for lr in [0.03, 0.1]:
            for md in [2, 3]:
                add("tree", "GradientBoostingRegressor",
                    {"n_estimators": n, "learning_rate": lr, "max_depth": md,
                     "subsample": 0.9},
                    lambda n=n, lr=lr, md=md: GradientBoostingRegressor(
                        n_estimators=n, learning_rate=lr, max_depth=md,
                        subsample=0.9, random_state=RS), False)
    for lr in [0.03, 0.1]:
        for leaves in [7, 15, 31]:
            for l2 in [0.0, 1.0]:
                add("tree", "HistGradientBoostingRegressor",
                    {"learning_rate": lr, "max_leaf_nodes": leaves,
                     "l2_regularization": l2, "max_iter": 300},
                    lambda lr=lr, leaves=leaves, l2=l2: HistGradientBoostingRegressor(
                        learning_rate=lr, max_leaf_nodes=leaves,
                        l2_regularization=l2, max_iter=300,
                        min_samples_leaf=5, random_state=RS), False)

    # ---------------- MLP ----------------
    for hl in [(16,), (32,), (64,), (32, 16), (64, 32)]:
        for a in [1e-4, 1e-2, 1.0]:
            add("mlp", "MLPRegressor", {"hidden_layer_sizes": hl, "alpha": a},
                lambda hl=hl, a=a: MLPRegressor(
                    hidden_layer_sizes=hl, alpha=a, max_iter=4000,
                    learning_rate_init=0.01, random_state=RS), True)
    return G

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
CACHE = Path("/tmp/ordreg_pipecache")

_DATA = {}


def _data():
    if "d" not in _DATA:
        d, X, y = get_data(TASK)
        _DATA.update(d=d, X=X, y=y)
    return _DATA["d"], _DATA["X"], _DATA["y"]


def _grid():
    if "g" not in _DATA:
        _DATA["g"] = base_grid()
    return _DATA["g"]


def evaluate(job):
    """job = (base_index, feature_name, tune_cuts). Returns a result row."""
    bi, fname, tune = job
    fam, base, params, factory, wants_scale = _grid()[bi]
    d, X, y = _data()
    fcols = FEATURE_VARIANTS[fname]
    scale = bool(wants_scale)

    def make():
        pipe = make_pipeline(
            OrdinalRegressor(base_estimator=factory(), tune_cuts=tune),
            fcols, TASK, scale=scale)
        return pipe

    res = logo_evaluate(make, d, X, y, TASK)
    row = dict(base_index=bi, family=fam, base=base,
               params=json.dumps(params, default=str),
               features=fname, scale=scale, tune_cuts=tune)
    if res.get("ok"):
        row.update({k: v for k, v in res.items() if k != "ok"})
    else:
        row["error"] = res.get("error")
    return row


def run(jobs, workers, tag):
    t0 = time.time()
    rows = []
    if workers > 1:
        with mp.Pool(workers) as pool:
            for i, row in enumerate(pool.imap_unordered(evaluate, jobs, chunksize=4), 1):
                rows.append(row)
                if i % 100 == 0:
                    best = max((r.get("cv_mean") or -9 for r in rows), default=-9)
                    print(f"  [{tag}] {i}/{len(jobs)} best={best:.4f} "
                          f"{time.time()-t0:.0f}s", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rows.append(evaluate(job))
    print(f"  [{tag}] done {len(rows)} rows in {time.time()-t0:.0f}s", flush=True)
    return rows


def main(workers=2, n_stage2=220):
    """Two-stage sweep.

    Stage 1 scores every (base regressor x feature variant) with tune_cuts=False
    (cheap).  Stage 2 re-scores the promising ones with tune_cuts=True, which
    costs ~10x more because of the coordinate ascent on the cut points.  The
    stage-2 shortlist is the union of the global top `n_stage2` and, for every
    distinct base regressor, its own best feature variant -- so no base family
    is silently dropped by the screen.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    grid = _grid()
    _data()
    print(f"{len(grid)} base regressors x {len(FEATURE_VARIANTS)} feature "
          f"variants = {len(grid)*len(FEATURE_VARIANTS)} stage-1 configs",
          flush=True)

    jobs1 = [(bi, f, False) for bi in range(len(grid)) for f in FEATURE_VARIANTS]
    rows = run(jobs1, workers, "stage1")

    ok = [r for r in rows if r.get("cv_mean") is not None]
    ok.sort(key=lambda r: -r["cv_mean"])
    short = {(r["base_index"], r["features"]) for r in ok[:n_stage2]}
    seen = set()
    for r in ok:                       # best feature variant per base regressor
        if r["base"] not in seen:
            seen.add(r["base"])
            short.add((r["base_index"], r["features"]))
    jobs2 = [(bi, f, True) for bi, f in sorted(short)]
    print(f"stage-2 shortlist: {len(jobs2)} configs with tune_cuts=True", flush=True)
    rows += run(jobs2, workers, "stage2")

    path = save("ordreg", rows)
    n_err = sum(1 for r in rows if r.get("error"))
    print(f"wrote {len(rows)} rows -> {path} ({n_err} failed configs)")
    return rows


if __name__ == "__main__":
    w = 2
    if "--workers" in sys.argv:
        w = int(sys.argv[sys.argv.index("--workers") + 1])
    n2 = 220
    if "--stage2" in sys.argv:
        n2 = int(sys.argv[sys.argv.index("--stage2") + 1])
    main(w, n2)
