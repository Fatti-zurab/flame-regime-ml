"""
Wide classifier-family sweep for Task A (6 ordered flame-instability regimes).

Protocol: every configuration is scored ONLY through `logo_evaluate`
(LeaveOneGroupOut over the 8 training blocks). The C2H4 test set is never
loaded or touched. All estimators run with n_jobs=1.

Families covered (none previously tried in this project):
  SVC (rbf / poly / linear / sigmoid), KNeighbors, ExtraTrees,
  HistGradientBoosting, LDA / QDA, GaussianNB, RidgeClassifier,
  LogisticRegression (l1 / elasticnet via saga), Bagging (shallow trees and
  SVC), AdaBoost, CalibratedClassifierCV over the leaders.
  GaussianProcessClassifier is available behind --gp (off by default: it is
  the one family whose cost is not worth its score here).

Search shape (staged so the sweep completes in a sane wall-clock):
  stage 1 : every base config x all 7 FEATURE_VARIANTS, plain framing
  stage 2 : the strongest base configs (global top-N plus a per-family
            quota so no family is starved) x all 7 variants, Frank-Hall
            OrdinalClassifier framing
  stage 3 : CalibratedClassifierCV(cv=3) over the best 3 distinct base
            configs x all 7 variants x both framings

A per-(family, framing) time guard blacklists any combination whose first
evaluation exceeds SLOW_EVAL_S, so one pathological family cannot stall the
sweep.

Run:  .venv/bin/python src/search_classifiers.py
Writes results/search/classifiers.csv
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE
from impute_ma import MarksteinImputer
from models import ColumnSelector
from physics_features import PhysicsResidual, threshold_for
from search_common import (FEATURE_VARIANTS, get_data, logo_evaluate,
                           make_pipeline, save)
from ordinal import OrdinalClassifier

TASK = "A"
RS = RANDOM_STATE
FEATS = list(FEATURE_VARIANTS)

SLOW_EVAL_S = 90.0       # blacklist a (family, framing) whose first eval exceeds this
ORDINAL_TOP_N = 90       # global leaders promoted to the ordinal stage
ORDINAL_PER_FAMILY = 6   # plus this many best per family, so every family is tried
USE_GP = "--gp" in sys.argv

# --------------------------------------------------------------------------
# Fold-level preprocessing cache
# --------------------------------------------------------------------------
# `make_pipeline` puts MarksteinImputer + PhysicsResidual in front of every
# estimator. Those two steps cost ~0.8 s per fold and account for ~99% of the
# sweep's runtime, yet they do not depend on the classifier at all -- for a
# given LOGO fold their fitted state and their output are identical for every
# configuration. `CachedPrep` fits them once per (fit-rows) key and reuses the
# result, which is exactly equivalent to the uncached pipeline (verified in
# tests/_check below) while making a few thousand configurations feasible.
#
# The cache is keyed by the row index of the frame passed to fit/transform, so
# a training fold and a validation fold can never be confused, and nothing is
# ever fitted on rows outside the fold.
_PREP_FIT: dict = {}
_PREP_TR: dict = {}


class CachedPrep(BaseEstimator, TransformerMixin):
    """MarksteinImputer -> PhysicsResidual, memoized per fold."""

    def __init__(self, task_key: str = "A"):
        self.task_key = task_key

    def fit(self, X, y=None):
        self.key_ = (self.task_key, tuple(np.asarray(X.index)))
        got = _PREP_FIT.get(self.key_)
        if got is None:
            ma = MarksteinImputer().fit(X, y)
            Xt = ma.transform(X)
            ph = PhysicsResidual(threshold=threshold_for(self.task_key)).fit(Xt, y)
            got = (ma, ph)
            _PREP_FIT[self.key_] = got
            _PREP_TR[(self.key_, self.key_[1])] = ph.transform(Xt)
        self.ma_, self.ph_ = got
        return self

    def transform(self, X):
        tkey = (self.key_, tuple(np.asarray(X.index)))
        out = _PREP_TR.get(tkey)
        if out is None:
            out = self.ph_.transform(self.ma_.transform(X))
            _PREP_TR[tkey] = out
        return out


def cached_pipeline(clf, features, task_key="A", scale=False):
    """Same estimator as `make_pipeline(..., use_physics=True)`, memoized."""
    steps = [("prep", CachedPrep(task_key)), ("sel", ColumnSelector(features))]
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)



def configs():
    """(family, params, estimator_factory, needs_scale, has_predict_proba)."""
    out = []

    def add(family, params, factory, scale, proba=True):
        out.append((family, params, factory, scale, proba))

    # ---- SVC -------------------------------------------------------------
    for C in [0.01, 0.1, 1, 10, 100, 1000]:
        for cw in [None, "balanced"]:
            for g in ["scale", "auto", 0.01, 0.1, 1.0]:
                add("SVC_rbf", dict(kernel="rbf", C=C, gamma=g, class_weight=cw),
                    lambda C=C, g=g, cw=cw: SVC(kernel="rbf", C=C, gamma=g,
                                                class_weight=cw, probability=True,
                                                random_state=RS), True)
            add("SVC_linear", dict(kernel="linear", C=C, class_weight=cw),
                lambda C=C, cw=cw: SVC(kernel="linear", C=C, class_weight=cw,
                                       probability=True, random_state=RS), True)
            for deg in [2, 3]:
                add("SVC_poly", dict(kernel="poly", C=C, degree=deg,
                                     gamma="scale", class_weight=cw),
                    lambda C=C, deg=deg, cw=cw: SVC(kernel="poly", C=C, degree=deg,
                                                    gamma="scale", class_weight=cw,
                                                    probability=True,
                                                    random_state=RS), True)
            add("SVC_sigmoid", dict(kernel="sigmoid", C=C, gamma="scale",
                                    class_weight=cw),
                lambda C=C, cw=cw: SVC(kernel="sigmoid", C=C, gamma="scale",
                                       class_weight=cw, probability=True,
                                       random_state=RS), True)

    # ---- KNN -------------------------------------------------------------
    for k in [1, 3, 5, 7, 9, 11]:
        for w in ["uniform", "distance"]:
            for p in [1, 2]:
                add("KNN", dict(n_neighbors=k, weights=w, p=p),
                    lambda k=k, w=w, p=p: KNeighborsClassifier(
                        n_neighbors=k, weights=w, p=p, n_jobs=1), True)

    # ---- ExtraTrees ------------------------------------------------------
    for depth in [None, 3, 5, 8]:
        for leaf in [1, 2, 4]:
            for cw in [None, "balanced"]:
                add("ExtraTrees", dict(n_estimators=200, max_depth=depth,
                                       min_samples_leaf=leaf, class_weight=cw),
                    lambda depth=depth, leaf=leaf, cw=cw: ExtraTreesClassifier(
                        n_estimators=200, max_depth=depth, min_samples_leaf=leaf,
                        class_weight=cw, random_state=RS, n_jobs=1), False)

    # ---- HistGradientBoosting -------------------------------------------
    for lr in [0.03, 0.1, 0.3]:
        for leaves in [3, 7, 15, 31]:
            for leaf in [1, 10]:
                for l2 in [0.0, 1.0]:
                    add("HistGB", dict(learning_rate=lr, max_leaf_nodes=leaves,
                                       min_samples_leaf=leaf,
                                       l2_regularization=l2, max_iter=100),
                        lambda lr=lr, leaves=leaves, leaf=leaf, l2=l2:
                            HistGradientBoostingClassifier(
                                learning_rate=lr, max_leaf_nodes=leaves,
                                min_samples_leaf=leaf, l2_regularization=l2,
                                max_iter=100, early_stopping=False,
                                random_state=RS), False)

    # ---- LDA / QDA -------------------------------------------------------
    for solver in ["lsqr", "eigen"]:
        for sh in ["auto", 0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
            add("LDA", dict(solver=solver, shrinkage=sh),
                lambda solver=solver, sh=sh: LinearDiscriminantAnalysis(
                    solver=solver, shrinkage=sh), True)
    add("LDA", dict(solver="svd"),
        lambda: LinearDiscriminantAnalysis(solver="svd"), True)
    for rp in [0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        add("QDA", dict(reg_param=rp),
            lambda rp=rp: QuadraticDiscriminantAnalysis(reg_param=rp), True)

    # ---- GaussianNB ------------------------------------------------------
    for vs in [1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1.0]:
        add("GaussianNB", dict(var_smoothing=vs),
            lambda vs=vs: GaussianNB(var_smoothing=vs), True)

    # ---- RidgeClassifier (no predict_proba -> plain framing only) --------
    for a in [0.01, 0.1, 1, 10, 100, 1000]:
        for cw in [None, "balanced"]:
            add("Ridge", dict(alpha=a, class_weight=cw),
                lambda a=a, cw=cw: RidgeClassifier(alpha=a, class_weight=cw,
                                                   random_state=RS),
                True, proba=False)

    # ---- LogisticRegression, saga l1 / elasticnet ------------------------
    for C in [0.01, 0.1, 1, 10, 100]:
        for cw in [None, "balanced"]:
            add("LogReg_l1", dict(penalty="l1", C=C, class_weight=cw,
                                  solver="saga"),
                lambda C=C, cw=cw: LogisticRegression(
                    penalty="l1", C=C, class_weight=cw, solver="saga",
                    max_iter=5000, n_jobs=1, random_state=RS), True)
            for l1r in [0.15, 0.5, 0.85]:
                add("LogReg_en", dict(penalty="elasticnet", C=C, l1_ratio=l1r,
                                      class_weight=cw, solver="saga"),
                    lambda C=C, cw=cw, l1r=l1r: LogisticRegression(
                        penalty="elasticnet", C=C, l1_ratio=l1r,
                        class_weight=cw, solver="saga", max_iter=5000,
                        n_jobs=1, random_state=RS), True)

    # ---- Bagging ---------------------------------------------------------
    for depth in [2, 3, 5, None]:
        for mf in [0.6, 1.0]:
            add("Bagging_tree", dict(base="tree", max_depth=depth,
                                     n_estimators=100, max_features=mf),
                lambda depth=depth, mf=mf: BaggingClassifier(
                    estimator=DecisionTreeClassifier(max_depth=depth,
                                                     random_state=RS),
                    n_estimators=100, max_features=mf, random_state=RS,
                    n_jobs=1), False)
    for C in [1, 10, 100]:
        for g in ["scale", 0.1]:
            add("Bagging_svc", dict(base="svc", C=C, gamma=g, n_estimators=25),
                lambda C=C, g=g: BaggingClassifier(
                    estimator=SVC(kernel="rbf", C=C, gamma=g, probability=True,
                                  random_state=RS),
                    n_estimators=25, random_state=RS, n_jobs=1), True)

    # ---- AdaBoost --------------------------------------------------------
    for depth in [1, 2, 3]:
        for n in [50, 150]:
            for lr in [0.05, 0.3, 1.0]:
                add("AdaBoost", dict(max_depth=depth, n_estimators=n,
                                     learning_rate=lr),
                    lambda depth=depth, n=n, lr=lr: AdaBoostClassifier(
                        estimator=DecisionTreeClassifier(max_depth=depth,
                                                         random_state=RS),
                        n_estimators=n, learning_rate=lr, random_state=RS),
                    False)

    # ---- GaussianProcess (opt-in; slow relative to its score) ------------
    if USE_GP:
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF, Matern
        for ls in [0.5, 1.0, 3.0]:
            add("GP_rbf", dict(kernel=f"RBF(length_scale={ls})"),
                lambda ls=ls: GaussianProcessClassifier(
                    kernel=1.0 * RBF(ls), random_state=RS, n_jobs=1), True)
        for nu in [1.5, 2.5]:
            add("GP_matern", dict(kernel=f"Matern(nu={nu})"),
                lambda nu=nu: GaussianProcessClassifier(
                    kernel=1.0 * Matern(1.0, nu=nu), random_state=RS,
                    n_jobs=1), True)

    return out


def _mk(factory, cols, scale, framing):
    def build():
        clf = factory()
        if framing == "ordinal":
            clf = OrdinalClassifier(base_estimator=clf)
        return cached_pipeline(clf, cols, TASK, scale=scale)
    return build


def main():
    d, X, y = get_data(TASK)
    cfgs = configs()
    rows, slow = [], set()
    t0 = time.time()

    def evaluate(family, params_json, factory, scale, feats, framing):
        """One guarded evaluation; appends a row on success."""
        if (family, framing) in slow:
            return None
        t = time.time()
        r = logo_evaluate(_mk(factory, FEATURE_VARIANTS[feats], scale, framing),
                          d, X, y, TASK)
        dt = time.time() - t
        if dt > SLOW_EVAL_S:
            slow.add((family, framing))
            print(f"    [slow] blacklisting {family}/{framing} ({dt:.0f}s)",
                  flush=True)
        if not r.get("ok"):
            return None
        row = dict(family=family, params=params_json, features=feats,
                   scale=scale, framing=framing, fit_seconds=round(dt, 3))
        row.update({k: v for k, v in r.items() if k != "ok"})
        rows.append(row)
        return row

    # ---------------- stage 1: every config, plain framing ---------------
    print(f"stage 1: {len(cfgs)} configs x {len(FEATS)} feature sets (plain)",
          flush=True)
    best_by_cfg = {}
    for i, (family, params, factory, scale, proba) in enumerate(cfgs):
        pj = json.dumps(params, sort_keys=True, default=str)
        best = -1.0
        for feats in FEATS:
            row = evaluate(family, pj, factory, scale, feats, "plain")
            if row:
                best = max(best, row["cv_mean"])
        best_by_cfg[(family, pj)] = best
        if (i + 1) % 40 == 0:
            top = max((r["cv_mean"] for r in rows), default=0)
            print(f"  {i+1}/{len(cfgs)} configs  rows={len(rows)}  "
                  f"best={top:.4f}  {time.time()-t0:.0f}s", flush=True)

    # ---------------- stage 2: ordinal framing for the leaders -----------
    by_key = {(f, json.dumps(p, sort_keys=True, default=str)): (fa, sc, pr)
              for f, p, fa, sc, pr in cfgs}
    ranked = sorted(best_by_cfg.items(), key=lambda kv: -kv[1])
    promote, per_family = [], {}
    for key, score in ranked:
        fam = key[0]
        n_fam = per_family.get(fam, 0)
        if len(promote) < ORDINAL_TOP_N or n_fam < ORDINAL_PER_FAMILY:
            if not by_key[key][2]:          # no predict_proba -> cannot go ordinal
                continue
            promote.append(key)
            per_family[fam] = n_fam + 1
    print(f"stage 2: ordinal framing for {len(promote)} configs x {len(FEATS)}",
          flush=True)
    for j, key in enumerate(promote):
        factory, scale, _ = by_key[key]
        for feats in FEATS:
            evaluate(key[0], key[1], factory, scale, feats, "ordinal")
        if (j + 1) % 25 == 0:
            top = max((r["cv_mean"] for r in rows), default=0)
            print(f"  {j+1}/{len(promote)}  rows={len(rows)}  best={top:.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    # ---------------- stage 3: calibration over the top 3 ----------------
    seen, cal = set(), []
    for row in sorted(rows, key=lambda r: -r["cv_mean"]):
        key = (row["family"], row["params"])
        if key in seen or key not in by_key:
            continue
        seen.add(key)
        cal.append(key)
        if len(cal) >= 3:
            break
    print(f"stage 3: calibration over {len(cal)} leaders", flush=True)
    for key in cal:
        factory, scale, _ = by_key[key]
        cfam = f"Calibrated[{key[0]}]"
        cfac = (lambda factory=factory: CalibratedClassifierCV(
            factory(), cv=3, method="sigmoid"))
        for feats in FEATS:
            for framing in ("plain", "ordinal"):
                evaluate(cfam, key[1], cfac, scale, feats, framing)

    path = save("classifiers", rows)
    top = sorted(rows, key=lambda r: -r["cv_mean"])[:15]
    print(f"\nwrote {len(rows)} rows -> {path}  ({time.time()-t0:.0f}s)")
    for r in top:
        print(f"  {r['cv_mean']:.4f} +/- {r['cv_std']:.4f}  {r['family']:22s} "
              f"{r['features']:14s} {r['framing']:7s} {r['params']}")
    return rows


if __name__ == "__main__":
    main()
