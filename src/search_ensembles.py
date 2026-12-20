"""
ENSEMBLE search for task A (6 ordered regimes) + an empirical WINNER'S CURSE
measurement, both scored strictly by LeaveOneGroupOut over the 8 training
blocks through `search_common.logo_evaluate`.

Protocol
--------
  * Every configuration is scored ONLY via search_common.logo_evaluate.
  * The C2H4 test set is never loaded or touched.
  * Every estimator runs with n_jobs=1 (four agents share four cores).

What is searched
----------------
  singles     -- the base learners on their own, so "did the ensemble help?"
                 is answered against a matched baseline, not a remembered one.
  voting      -- VotingClassifier, hard and soft, over subsets of a pool of
                 eight diverse learners, plus a few weighting schemes.
  stacking    -- StackingClassifier with a LogisticRegression / RidgeClassifier
                 meta-learner. CAVEAT: the internal cv cannot be LOGO (the
                 pipeline has no access to the block labels), so it is a plain
                 StratifiedKFold(3 or 5) over rows. Consecutive rows inside a
                 block are one 2.5 cm/s step apart and near-duplicated, so the
                 meta-features are optimistic; the OUTER LOGO score is still
                 honest, but the meta-learner is trained on leaky inputs and
                 that is a real handicap of stacking here, not a scoring bug.
  ordinal avg -- average the predicted regime INDEX across members and round.
                 For an ordered target this respects the geometry that hard
                 label voting throws away (voting cannot output IV when the
                 members say III and V; averaging can).
  bagging     -- BaggingClassifier over shallow trees / small MLPs, and over
                 OrdinalRegressor.

Winner's curse
--------------
  wc1  distribution of cv_mean over a pool of arbitrary random configurations,
       with the bootstrap expectation of the max of n draws.
  wc2  honest half-split selection: split the 8 blocks into two halves of 4,
       select the best of n configurations by LOGO CV inside half A, then read
       that configuration's LOGO CV score inside half B. Both numbers come from
       logo_evaluate; the gap "max on A minus selected-config's score on B" is
       a direct estimate of the selection optimism at pool size n.

Usage:  .venv/bin/python src/search_ensembles.py [--stages all|ens|wc]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (BaggingClassifier, ExtraTreesClassifier,
                              ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import (LogisticRegression, Ridge, RidgeClassifier)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from config import RANDOM_STATE
from ordinal import OrdinalClassifier
from ordinal_regression import OrdinalRegressor
from search_common import (ALL_COLS, FEATURE_VARIANTS, TASKS, get_data,
                           logo_evaluate, make_pipeline, save)

RS = RANDOM_STATE
# Cut-point grid for OrdinalRegressor. 40 (the default) costs 3*5*40 QWK
# evaluations per fit; 15 is within noise here and the search is CPU-bound on a
# shared four-core box.
NG = 15
TASK = "A"
SCRATCH = Path("/tmp/claude-1002/-home-dev2-BTP/"
               "4fcd6d55-48a4-47b0-9c09-0258c513e1d3/scratchpad")
SCRATCH.mkdir(parents=True, exist_ok=True)
LOG = SCRATCH / "ens_rows.jsonl"


def sc(est):
    """Wrap a scale-sensitive learner in its own scaler.

    Members live inside ONE outer pipeline, so scaling has to be per member;
    a single outer StandardScaler would force it on the trees as well.
    """
    return Pipeline([("sc", StandardScaler()), ("c", est)])


# ---------------------------------------------------------------------
# Ordinal-space averaging
# ---------------------------------------------------------------------
class MeanOrdinalEnsemble(BaseEstimator, ClassifierMixin):
    """Average the predicted regime INDEX over members, then round.

    mode="pred"      arithmetic mean of the members' integer predictions
    mode="expected"  mean of the members' probability-weighted expected index
                     (needs predict_proba; smoother, no member-level rounding)
    """

    def __init__(self, estimators=None, weights=None, mode="pred"):
        self.estimators = estimators
        self.weights = weights
        self.mode = mode

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimators_ = [clone(e).fit(X, y) for _, e in self.estimators]
        w = np.ones(len(self.estimators_)) if self.weights is None \
            else np.asarray(self.weights, dtype=float)
        self.w_ = w / w.sum()
        return self

    def _z(self, X):
        cols = []
        for e in self.estimators_:
            if self.mode == "expected" and hasattr(e, "predict_proba"):
                p = np.asarray(e.predict_proba(X), dtype=float)
                cls = np.asarray(getattr(e, "classes_", self.classes_), dtype=float)
                cols.append(p @ cls)
            else:
                cols.append(np.asarray(e.predict(X), dtype=float))
        return np.column_stack(cols) @ self.w_

    def predict(self, X):
        z = np.rint(self._z(X)).astype(int)
        return np.clip(z, self.classes_.min(), self.classes_.max())


# ---------------------------------------------------------------------
# Base learner pool
# ---------------------------------------------------------------------
def base_pool() -> dict:
    """name -> factory.  Sizes are kept modest: n=93 rows, four shared cores."""
    return {
        "dt": lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=2,
                                             class_weight="balanced", random_state=RS),
        "lr": lambda: sc(LogisticRegression(C=1.0, max_iter=4000,
                                            class_weight="balanced", random_state=RS)),
        "rf": lambda: RandomForestClassifier(n_estimators=60, max_depth=6,
                                             min_samples_leaf=1, max_features="sqrt",
                                             class_weight="balanced_subsample",
                                             random_state=RS, n_jobs=1),
        "et": lambda: ExtraTreesClassifier(n_estimators=60, max_depth=None,
                                           class_weight="balanced",
                                           random_state=RS, n_jobs=1),
        "gb": lambda: GradientBoostingClassifier(n_estimators=60, max_depth=2,
                                                 learning_rate=0.1,
                                                 min_samples_leaf=3,
                                                 subsample=0.8, random_state=RS),
        "mlp": lambda: sc(MLPClassifier(hidden_layer_sizes=(32,), alpha=0.1,
                                        learning_rate_init=0.01, max_iter=1200,
                                        random_state=RS)),
        "svc": lambda: sc(SVC(C=10.0, gamma="scale", probability=True,
                              class_weight="balanced", random_state=RS)),
        "knn": lambda: sc(KNeighborsClassifier(n_neighbors=5, weights="distance",
                                               n_jobs=1)),
    }


def ordinal_pool() -> dict:
    """Ordinal members: OrdinalRegressor (regress+cut) and OrdinalClassifier."""
    return {
        "or_ridge": lambda: OrdinalRegressor(sc(Ridge(alpha=1.0, random_state=RS)), n_grid=NG),
        "or_svr": lambda: OrdinalRegressor(sc(SVR(C=10.0, gamma="scale", epsilon=0.1)), n_grid=NG),
        "or_gbr": lambda: OrdinalRegressor(GradientBoostingRegressor(
            n_estimators=60, max_depth=2, learning_rate=0.1, random_state=RS),
            n_grid=NG),
        "or_rf": lambda: OrdinalRegressor(RandomForestRegressor(
            n_estimators=60, max_depth=6, random_state=RS, n_jobs=1), n_grid=NG),
        "or_knn": lambda: OrdinalRegressor(sc(KNeighborsRegressor(
            n_neighbors=5, weights="distance", n_jobs=1)), n_grid=NG),
        "or_et": lambda: OrdinalRegressor(ExtraTreesRegressor(
            n_estimators=60, random_state=RS, n_jobs=1), n_grid=NG),
        "oc_lr": lambda: OrdinalClassifier(sc(LogisticRegression(
            C=1.0, max_iter=4000, class_weight="balanced", random_state=RS))),
        "oc_rf": lambda: OrdinalClassifier(RandomForestClassifier(
            n_estimators=60, max_depth=6, class_weight="balanced_subsample",
            random_state=RS, n_jobs=1)),
        "oc_gb": lambda: OrdinalClassifier(GradientBoostingClassifier(
            n_estimators=60, max_depth=2, random_state=RS)),
        "oc_dt": lambda: OrdinalClassifier(DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=2, class_weight="balanced",
            random_state=RS)),
    }


# ---------------------------------------------------------------------
# Scoring helper -- ALWAYS goes through logo_evaluate
# ---------------------------------------------------------------------
ROWS: list[dict] = []
_T0 = time.time()


def record(approach, members, params, feats_name, res, extra=None):
    row = {"approach": approach, "members": members,
           "params": json.dumps(params, sort_keys=True), "features": feats_name}
    row.update({k: v for k, v in res.items() if k != "ok"})
    if extra:
        row.update(extra)
    ROWS.append(row)
    with LOG.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def score(approach, members, params, feats_name, clf_factory, d, X, y,
          use_physics=True, verbose=True):
    feats = FEATURE_VARIANTS[feats_name]
    res = logo_evaluate(lambda: make_pipeline(clf_factory(), feats, TASK,
                                              scale=False, use_physics=use_physics),
                        d, X, y, TASK)
    if not res.get("ok"):
        row = record(approach, members, params, feats_name,
                     {"cv_mean": np.nan, "cv_std": np.nan, "n_folds": 0,
                      "error": res.get("error", "")})
        if verbose:
            print(f"  [{time.time()-_T0:6.0f}s] FAIL {approach:10s} {members[:40]:40s} "
                  f"{res.get('error','')[:60]}", flush=True)
        return row
    row = record(approach, members, params, feats_name, res)
    if verbose:
        print(f"  [{time.time()-_T0:6.0f}s] {res['cv_mean']:.4f} +/- {res['cv_std']:.3f} "
              f"{approach:10s} {feats_name:14s} {members[:60]}", flush=True)
    return row


# ---------------------------------------------------------------------
# Stage 1 -- single models (the matched baseline)
# ---------------------------------------------------------------------
def stage_singles(d, X, y):
    print("\n=== stage: singles ===", flush=True)
    pool, opool = base_pool(), ordinal_pool()
    for fname in ["physics+resid", "physics", "compact+resid", "linear+resid"]:
        for name, fac in pool.items():
            score("single", name, {}, fname, fac, d, X, y)
    for fname in ["physics+resid", "physics"]:
        for name, fac in opool.items():
            score("single_ord", name, {}, fname, fac, d, X, y)


# ---------------------------------------------------------------------
# Stage 2 -- voting
# ---------------------------------------------------------------------
def voting_factory(names, pool, voting, weights=None):
    def f():
        return VotingClassifier([(n, pool[n]()) for n in names], voting=voting,
                                weights=weights, n_jobs=1)
    return f


def stage_voting(d, X, y, rng):
    print("\n=== stage: voting ===", flush=True)
    pool = base_pool()
    names = list(pool)
    # every 3-subset of the eight learners, both voting rules, on physics+resid
    trips = list(itertools.combinations(names, 3))
    best3 = []
    for sub in trips:
        r = score("voting", "+".join(sub), {"voting": "soft"}, "physics+resid",
                  voting_factory(sub, pool, "soft"), d, X, y)
        if np.isfinite(r.get("cv_mean", np.nan)):
            best3.append((r["cv_mean"], sub))
    best3.sort(reverse=True)
    # hard voting on the twelve best 3-subsets: is the gain the members or the rule?
    for _, sub in best3[:12]:
        score("voting", "+".join(sub), {"voting": "hard"}, "physics+resid",
              voting_factory(sub, pool, "hard"), d, X, y)
    # larger subsets, sampled
    bigger = []
    for k in [2, 4, 5, 6, 7, 8]:
        combos = list(itertools.combinations(names, k))
        rng.shuffle(combos)
        bigger += combos[: {2: 10, 4: 10, 5: 6, 6: 5, 7: 4, 8: 1}[k]]
    for sub in bigger:
        for vt in ["soft", "hard"]:
            score("voting", "+".join(sub), {"voting": vt}, "physics+resid",
                  voting_factory(sub, pool, vt), d, X, y)
    # the six best 3-subsets, carried to the other feature variants
    for _, sub in best3[:6]:
        for fname in ["physics", "compact+resid", "linear+resid", "resid_only"]:
            score("voting", "+".join(sub), {"voting": "soft"}, fname,
                  voting_factory(sub, pool, "soft"), d, X, y)
    # weighted soft voting over the best few subsets
    wsets = [(3, 1, 1), (1, 3, 1), (1, 1, 3), (2, 2, 1), (2, 1, 2), (1, 2, 2)]
    for _, sub in best3[:4]:
        for w in wsets:
            score("voting_w", "+".join(sub), {"voting": "soft", "weights": list(w)},
                  "physics+resid", voting_factory(sub, pool, "soft", list(w)),
                  d, X, y)


# ---------------------------------------------------------------------
# Stage 3 -- stacking
# ---------------------------------------------------------------------
def stacking_factory(names, pool, final, cv, passthrough):
    def f():
        fin = (LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced",
                                  random_state=RS) if final == "logistic"
               else RidgeClassifier(alpha=1.0, class_weight="balanced",
                                    random_state=RS))
        return StackingClassifier([(n, pool[n]()) for n in names],
                                  final_estimator=sc(fin), cv=cv,
                                  passthrough=passthrough, n_jobs=1)
    return f


def stage_stacking(d, X, y):
    print("\n=== stage: stacking (internal cv is StratifiedKFold, NOT LOGO) ===",
          flush=True)
    pool = base_pool()
    subsets = [("dt", "lr", "svc"), ("lr", "rf", "svc"), ("rf", "gb", "lr"),
               ("dt", "lr", "knn"), ("lr", "svc", "knn"), ("rf", "gb", "svc"),
               ("dt", "lr", "rf", "svc"), ("dt", "lr", "rf", "gb", "svc", "knn")]
    for sub in subsets:
        for final in ["logistic", "ridge"]:
            score("stacking", "+".join(sub),
                  {"final": final, "cv": 5, "passthrough": False},
                  "physics+resid",
                  stacking_factory(sub, pool, final, 5, False), d, X, y)
    for sub in subsets[:4]:
        for cv, pt in [(3, False), (5, True)]:
            score("stacking", "+".join(sub),
                  {"final": "logistic", "cv": cv, "passthrough": pt},
                  "physics+resid",
                  stacking_factory(sub, pool, "logistic", cv, pt), d, X, y)
    # the two strongest shapes on the other feature variants
    for sub in [("lr", "rf", "svc"), ("dt", "lr", "rf", "svc")]:
        for fname in ["physics", "compact+resid", "linear+resid", "resid_only"]:
            score("stacking", "+".join(sub), {"final": "logistic", "cv": 5,
                                              "passthrough": False}, fname,
                  stacking_factory(sub, pool, "logistic", 5, False), d, X, y)


# ---------------------------------------------------------------------
# Stage 4 -- averaging in ordinal space
# ---------------------------------------------------------------------
def mean_ord_factory(names, pool, mode, weights=None):
    def f():
        return MeanOrdinalEnsemble([(n, pool[n]()) for n in names],
                                   weights=weights, mode=mode)
    return f


def stage_ordinal_avg(d, X, y, rng):
    print("\n=== stage: ordinal-space averaging ===", flush=True)
    opool = ordinal_pool()
    bpool = base_pool()
    mixed = dict(opool)
    mixed.update({f"c_{k}": v for k, v in bpool.items()})
    names = list(opool)
    subs = []
    for k in [2, 3]:
        subs += list(itertools.combinations(names, k))
    rng.shuffle(subs)
    subs = subs[:32]
    best = []
    for sub in subs:
        r = score("ord_avg", "+".join(sub), {"mode": "pred"}, "physics+resid",
                  mean_ord_factory(sub, opool, "pred"), d, X, y)
        if np.isfinite(r.get("cv_mean", np.nan)):
            best.append((r["cv_mean"], sub))
    best.sort(reverse=True)
    # larger pools around the winners, plus the "expected index" variant
    for _, sub in best[:5]:
        for extra in names:
            if extra in sub:
                continue
            score("ord_avg", "+".join(sub + (extra,)), {"mode": "pred"},
                  "physics+resid", mean_ord_factory(sub + (extra,), opool, "pred"),
                  d, X, y)
    for _, sub in best[:5]:
        score("ord_avg", "+".join(sub), {"mode": "expected"}, "physics+resid",
              mean_ord_factory(sub, opool, "expected"), d, X, y)
        for fname in ["physics", "compact+resid", "linear+resid", "resid_only"]:
            score("ord_avg", "+".join(sub), {"mode": "pred"}, fname,
                  mean_ord_factory(sub, opool, "pred"), d, X, y)
    # ordinal members mixed with plain classifiers (indices averaged all the same)
    mixed_subs = []
    for _, sub in best[:3]:
        for c in ["c_rf", "c_gb", "c_svc", "c_lr", "c_dt"]:
            mixed_subs.append(sub + (c,))
    for sub in mixed_subs:
        score("ord_avg_mixed", "+".join(sub), {"mode": "pred"}, "physics+resid",
              mean_ord_factory(sub, mixed, "pred"), d, X, y)
    # weighted averaging on the best few
    for _, sub in best[:3]:
        if len(sub) != 3:
            continue
        for w in [(3, 1, 1), (1, 3, 1), (1, 1, 3), (2, 1, 1)]:
            score("ord_avg_w", "+".join(sub), {"mode": "pred", "weights": list(w)},
                  "physics+resid", mean_ord_factory(sub, opool, "pred", list(w)),
                  d, X, y)


# ---------------------------------------------------------------------
# Stage 5 -- bagging
# ---------------------------------------------------------------------
def stage_bagging(d, X, y):
    print("\n=== stage: bagging ===", flush=True)
    for n_est in [10, 30]:
        for mf in [0.6, 1.0]:
            for depth in [3, None]:
                score("bagging", f"tree(d={depth})",
                      {"n_estimators": n_est, "max_features": mf, "max_depth": depth},
                      "physics+resid",
                      lambda n=n_est, m=mf, dp=depth: BaggingClassifier(
                          DecisionTreeClassifier(max_depth=dp, min_samples_leaf=2,
                                                 class_weight="balanced",
                                                 random_state=RS),
                          n_estimators=n, max_features=m, max_samples=0.8,
                          random_state=RS, n_jobs=1), d, X, y)
    for n_est in [10, 25]:
        for hl in [(8,), (16,), (32, 16)]:
            score("bagging", f"mlp{hl}", {"n_estimators": n_est,
                                          "hidden_layer_sizes": list(hl)},
                  "physics+resid",
                  lambda n=n_est, h=hl: BaggingClassifier(
                      sc(MLPClassifier(hidden_layer_sizes=h, alpha=0.1,
                                       learning_rate_init=0.01, max_iter=1500,
                                       random_state=RS)),
                      n_estimators=n, max_samples=0.8, random_state=RS, n_jobs=1),
                  d, X, y)
    for n_est in [10, 25]:
        for base, bname in [(lambda: sc(Ridge(alpha=1.0, random_state=RS)), "or_ridge"),
                            (lambda: sc(SVR(C=10.0, gamma="scale")), "or_svr"),
                            (lambda: DecisionTreeRegressor(max_depth=3, random_state=RS),
                             "or_tree")]:
            score("bagging_ord", f"bag({bname})", {"n_estimators": n_est},
                  "physics+resid",
                  lambda n=n_est, b=base: BaggingClassifier(
                      OrdinalRegressor(b(), n_grid=NG), n_estimators=n, max_samples=0.8,
                      random_state=RS, n_jobs=1), d, X, y)


# ---------------------------------------------------------------------
# Stage 6 -- follow-up around the strongest single model found
# ---------------------------------------------------------------------
def stage_around_best(d, X, y):
    """Ensembles built around OrdinalRegressor(Ridge) on the plain `physics` set.

    That configuration turned up in the RANDOM pool at cv_mean 0.837, above
    every deliberately designed model here, so the honest question is whether
    any ensemble can improve on it -- or whether it is itself a winner's-curse
    artefact of a 110-draw sweep. Both feature sets it likes are searched.
    """
    print("\n=== stage: around the best single ===", flush=True)
    opool = ordinal_pool()
    bpool = base_pool()
    ridge_alphas = [0.1, 1.0, 10.0, 100.0]
    for fname in ["physics", "physics+resid", "linear", "compact"]:
        for a in ridge_alphas:
            score("single_ord", f"or_ridge(a={a})", {"alpha": a}, fname,
                  lambda a=a: OrdinalRegressor(sc(Ridge(alpha=a, random_state=RS)),
                                               n_grid=NG), d, X, y)
    anchor = lambda: OrdinalRegressor(sc(Ridge(alpha=10.0, random_state=RS)),
                                      n_grid=NG)
    pool = {"or_ridge10": anchor}
    pool.update(opool)
    pool.update({f"c_{k}": v for k, v in bpool.items()})
    partners = ["or_gbr", "or_rf", "or_svr", "or_knn", "or_et", "oc_lr", "oc_rf",
                "c_rf", "c_svc", "c_gb", "c_dt", "c_lr"]
    for fname in ["physics", "physics+resid"]:
        for q in partners:
            score("ord_avg_anchor", f"or_ridge10+{q}", {"mode": "pred"}, fname,
                  mean_ord_factory(("or_ridge10", q), pool, "pred"), d, X, y)
        for q1, q2 in [("or_gbr", "or_rf"), ("or_gbr", "c_svc"), ("or_rf", "c_svc"),
                       ("or_gbr", "oc_lr"), ("c_rf", "c_svc"), ("or_gbr", "or_svr")]:
            score("ord_avg_anchor", f"or_ridge10+{q1}+{q2}", {"mode": "pred"}, fname,
                  mean_ord_factory(("or_ridge10", q1, q2), pool, "pred"), d, X, y)
    # weighted: does keeping the anchor dominant help?
    for w in [[3, 1], [5, 1], [2, 1]]:
        for q in ["or_gbr", "c_svc", "or_rf"]:
            score("ord_avg_anchor_w", f"or_ridge10+{q}", {"mode": "pred",
                                                          "weights": w}, "physics",
                  mean_ord_factory(("or_ridge10", q), pool, "pred", w), d, X, y)
    # bagging the anchor
    for n_est in [10, 30]:
        for fname in ["physics", "physics+resid"]:
            score("bagging_ord", "bag(or_ridge10)", {"n_estimators": n_est}, fname,
                  lambda n=n_est: BaggingClassifier(
                      OrdinalRegressor(sc(Ridge(alpha=10.0, random_state=RS)),
                                       n_grid=NG),
                      n_estimators=n, max_samples=0.8, random_state=RS, n_jobs=1),
                  d, X, y)


# =====================================================================
# WINNER'S CURSE
# =====================================================================
def random_config(rng):
    """One arbitrary-but-sane configuration, drawn from a broad space.

    Deliberately NOT a tuned space: the point is to see how far the maximum of
    many LOGO cv_means drifts above the typical one when the configurations are
    not systematically better than each other.
    """
    fname = rng.choice(list(FEATURE_VARIANTS))
    fam = rng.choice(["dt", "lr", "svc", "knn", "rf", "et", "gb", "or_ridge",
                      "or_svr", "or_knn", "or_tree", "oc_lr", "oc_dt"])
    p = {}
    if fam == "dt":
        p = {"max_depth": int(rng.choice([2, 3, 4, 5, 6])),
             "min_samples_leaf": int(rng.choice([1, 2, 3, 5]))}
        fac = lambda: DecisionTreeClassifier(max_depth=p["max_depth"],
                                             min_samples_leaf=p["min_samples_leaf"],
                                             class_weight="balanced", random_state=RS)
    elif fam == "lr":
        p = {"C": float(rng.choice([0.03, 0.1, 0.3, 1.0, 3.0, 10.0]))}
        fac = lambda: sc(LogisticRegression(C=p["C"], max_iter=4000,
                                            class_weight="balanced", random_state=RS))
    elif fam == "svc":
        p = {"C": float(rng.choice([0.3, 1.0, 3.0, 10.0, 30.0])),
             "gamma": float(rng.choice([0.03, 0.1, 0.3, 1.0]))}
        fac = lambda: sc(SVC(C=p["C"], gamma=p["gamma"], probability=False,
                             class_weight="balanced", random_state=RS))
    elif fam == "knn":
        p = {"n_neighbors": int(rng.choice([3, 5, 7, 9])),
             "weights": str(rng.choice(["uniform", "distance"]))}
        fac = lambda: sc(KNeighborsClassifier(n_neighbors=p["n_neighbors"],
                                              weights=p["weights"], n_jobs=1))
    elif fam in ("rf", "et"):
        p = {"n_estimators": 60, "max_depth": rng.choice([3, 6, None]),
             "max_features": str(rng.choice(["sqrt", "log2"]))}
        cls = RandomForestClassifier if fam == "rf" else ExtraTreesClassifier
        md = None if p["max_depth"] is None else int(p["max_depth"])
        p["max_depth"] = md
        fac = lambda: cls(n_estimators=60, max_depth=md,
                          max_features=p["max_features"], random_state=RS, n_jobs=1)
    elif fam == "gb":
        p = {"n_estimators": int(rng.choice([40, 80])),
             "max_depth": int(rng.choice([2, 3])),
             "learning_rate": float(rng.choice([0.05, 0.1, 0.2]))}
        fac = lambda: GradientBoostingClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            learning_rate=p["learning_rate"], random_state=RS)
    elif fam == "or_ridge":
        p = {"alpha": float(rng.choice([0.03, 0.1, 1.0, 10.0, 100.0]))}
        fac = lambda: OrdinalRegressor(sc(Ridge(alpha=p["alpha"], random_state=RS)), n_grid=NG)
    elif fam == "or_svr":
        p = {"C": float(rng.choice([0.3, 1.0, 3.0, 10.0, 30.0])),
             "gamma": float(rng.choice([0.03, 0.1, 0.3, 1.0]))}
        fac = lambda: OrdinalRegressor(sc(SVR(C=p["C"], gamma=p["gamma"])), n_grid=NG)
    elif fam == "or_knn":
        p = {"n_neighbors": int(rng.choice([3, 5, 7, 9]))}
        fac = lambda: OrdinalRegressor(sc(KNeighborsRegressor(
            n_neighbors=p["n_neighbors"], n_jobs=1)), n_grid=NG)
    elif fam == "or_tree":
        p = {"max_depth": int(rng.choice([2, 3, 4, 6]))}
        fac = lambda: OrdinalRegressor(DecisionTreeRegressor(
            max_depth=p["max_depth"], random_state=RS), n_grid=NG)
    elif fam == "oc_lr":
        p = {"C": float(rng.choice([0.1, 1.0, 10.0]))}
        fac = lambda: OrdinalClassifier(sc(LogisticRegression(
            C=p["C"], max_iter=4000, class_weight="balanced", random_state=RS)))
    else:
        p = {"max_depth": int(rng.choice([2, 3, 4, 5]))}
        fac = lambda: OrdinalClassifier(DecisionTreeClassifier(
            max_depth=p["max_depth"], class_weight="balanced", random_state=RS))
    return fam, str(fname), p, fac


def subset_data(d, blocks):
    """Rows of the training frame belonging to `blocks` (fuel|diluent|phi)."""
    key = d.fuel + "|" + d.diluent + "|" + d.phi.astype(str)
    m = key.isin(blocks).to_numpy()
    ds = d.loc[m].reset_index(drop=True)
    return ds, ds[ALL_COLS], ds[TASKS[TASK]["target"]].to_numpy()


def stage_winners_curse(d, X, y, rng, n_configs=110, n_splits=6, n_half=44):
    print("\n=== stage: winner's curse ===", flush=True)
    # ---- wc1: distribution of cv_mean over arbitrary configurations --------
    pool = []
    for i in range(n_configs):
        fam, fname, p, fac = random_config(rng)
        r = score("wc_random", fam, p, fname, fac, d, X, y)
        if np.isfinite(r.get("cv_mean", np.nan)):
            pool.append({"i": i, "fam": fam, "fname": fname, "p": p, "fac": fac,
                         "cv_mean": r["cv_mean"]})
    vals = np.array([c["cv_mean"] for c in pool])
    boot = {}
    rs = np.random.default_rng(0)
    for n in [1, 5, 10, 25, 50, 100, 200, 400, 800]:
        draws = rs.choice(vals, size=(4000, n), replace=True).max(axis=1)
        boot[n] = float(draws.mean())
    wc1 = {"n_configs": len(vals), "median": float(np.median(vals)),
           "mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
           "p90": float(np.percentile(vals, 90)), "max": float(vals.max()),
           "E_max_of_n": boot}
    print("WC1", json.dumps(wc1, indent=1), flush=True)
    (SCRATCH / "wc1.json").write_text(json.dumps(wc1, indent=1))

    # ---- wc2: honest half-split selection ---------------------------------
    key = (d.fuel + "|" + d.diluent + "|" + d.phi.astype(str)).unique()
    key = sorted(key)
    assert len(key) == 8, key
    cand = pool[:n_half]
    recs = []
    for s in range(n_splits):
        perm = list(rng.permutation(key))
        A, B = perm[:4], perm[4:]
        dA, XA, yA = subset_data(d, A)
        dB, XB, yB = subset_data(d, B)
        sa, sb = [], []
        for c in cand:
            ra = logo_evaluate(lambda c=c: make_pipeline(c["fac"](),
                                                         FEATURE_VARIANTS[c["fname"]],
                                                         TASK), dA, XA, yA, TASK)
            rb = logo_evaluate(lambda c=c: make_pipeline(c["fac"](),
                                                         FEATURE_VARIANTS[c["fname"]],
                                                         TASK), dB, XB, yB, TASK)
            sa.append(ra["cv_mean"] if ra.get("ok") else np.nan)
            sb.append(rb["cv_mean"] if rb.get("ok") else np.nan)
        recs.append({"split": s, "A": A, "B": B, "sa": sa, "sb": sb})
        print(f"  wc2 split {s} done [{time.time()-_T0:6.0f}s]", flush=True)
        (SCRATCH / "wc2_raw.json").write_text(json.dumps(recs))

    # optimism as a function of the number of configurations selected over
    out = {}
    rs = np.random.default_rng(1)
    for n in [1, 2, 5, 10, 20, 40, len(cand)]:
        if n > len(cand):
            continue
        gaps, sel_b, max_a = [], [], []
        for rec in recs:
            sa, sb = np.array(rec["sa"], float), np.array(rec["sb"], float)
            ok = np.isfinite(sa) & np.isfinite(sb)
            idx = np.where(ok)[0]
            if len(idx) < n:
                continue
            for _ in range(200):
                pick = rs.choice(idx, size=n, replace=False)
                j = pick[np.argmax(sa[pick])]
                gaps.append(sa[j] - sb[j])
                sel_b.append(sb[j])
                max_a.append(sa[j])
            # both directions (A selects, B validates and vice versa)
            for _ in range(200):
                pick = rs.choice(idx, size=n, replace=False)
                j = pick[np.argmax(sb[pick])]
                gaps.append(sb[j] - sa[j])
                sel_b.append(sa[j])
                max_a.append(sb[j])
        out[n] = {"mean_optimism": float(np.mean(gaps)),
                  "reported_cv_of_winner": float(np.mean(max_a)),
                  "honest_cv_of_winner": float(np.mean(sel_b)),
                  "se": float(np.std(gaps) / np.sqrt(len(gaps)))}
    wc2 = {"n_candidates": len(cand), "n_splits": n_splits, "by_n": out}
    print("WC2", json.dumps(wc2, indent=1), flush=True)
    (SCRATCH / "wc2.json").write_text(json.dumps(wc2, indent=1))
    return wc1, wc2


# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="all")
    ap.add_argument("--log", default=None,
                    help="jsonl progress file (lets two stage groups run side "
                         "by side and be merged afterwards)")
    ap.add_argument("--name", default="ensembles", help="csv basename")
    args = ap.parse_args()
    if args.log:
        globals()["LOG"] = Path(args.log)
    rng = np.random.default_rng(RS)
    d, X, y = get_data(TASK)
    print(f"train rows={len(d)}  blocks={d.groupby(['fuel','diluent','phi']).ngroups}",
          flush=True)

    # The csv is rewritten after every stage so a long run on a shared box
    # always leaves a usable file behind.
    if args.stages in ("all", "ens"):
        for fn in (stage_singles, stage_voting, stage_stacking,
                   stage_ordinal_avg, stage_bagging):
            fn(d, X, y, rng) if fn in (stage_voting, stage_ordinal_avg) \
                else fn(d, X, y)
            save(args.name, ROWS)
    if args.stages in ("all", "extra"):
        stage_around_best(d, X, y)
        save(args.name, ROWS)
    if args.stages in ("all", "wc"):
        stage_winners_curse(d, X, y, rng)
        save(args.name, ROWS)

    path = save(args.name, ROWS)
    print(f"\nwrote {len(ROWS)} rows -> {path}", flush=True)
    df = pd.DataFrame(ROWS)
    top = df[df.approach != "wc_random"].dropna(subset=["cv_mean"]) \
            .sort_values("cv_mean", ascending=False).head(15)
    print(top[["approach", "members", "features", "cv_mean", "cv_std"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
