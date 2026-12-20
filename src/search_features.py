"""
Feature-engineering + monotonic-constraint search (task A, LOGO over 8 blocks).

Two lines of attack, both scored ONLY through `search_common.logo_evaluate`:

  1. MONOTONIC CONSTRAINTS on a HistGradientBoostingRegressor wrapped in
     `OrdinalRegressor`. `monotonic_cst` is only supported for binary problems
     in the classifier, so the constraint is imposed on the regressed regime
     index instead, where it is exactly the physics: regime increases with S_L
     and with the residual S_L - S_L,crit, and decreases with Le.

  2. ENGINEERED FEATURE GROUPS from `feature_zoo`, crossed with several base
     learners and with SelectKBest / RFE to keep the dimension in check on 93
     rows.

Usage:  python src/search_features.py [--phase 1|2|3|all] [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import (RFE, SelectKBest, f_classif,
                                       mutual_info_classif)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RANDOM_STATE
from features import FEATURE_SETS
from impute_ma import MarksteinImputer
from models import ColumnSelector
from physics_features import PhysicsResidual, threshold_for
from search_common import PHYS_EXTRA, get_data, logo_evaluate, save
import feature_zoo as fz
from feature_zoo import FastOrdinalRegressor as OrdinalRegressor

TASK = "A"
RS = RANDOM_STATE

BASES = {
    "compact+resid": ["SL", "Le", "beta", "sigma", "is_CO2", "phi", "beta_Le"] + PHYS_EXTRA,
    "physics+resid": FEATURE_SETS["physics"] + PHYS_EXTRA,
    "resid_only": ["sl_residual", "sl_ratio", "Le", "SL", "is_CO2"],
}

ROWS: list[dict] = []
CKPT_TAG = ["features"]
_SEEN: set[tuple] = set()


# ---------------------------------------------------------------------
# pipeline construction
# ---------------------------------------------------------------------
def build_pipe(clf, features, groups=(), scale=False, extra_steps=()):
    steps = [("ma", MarksteinImputer()),
             ("phys", PhysicsResidual(threshold=threshold_for(TASK))),
             ("zoo", fz.FeatureZoo(groups)),
             ("sel", ColumnSelector(features))]
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.extend(extra_steps)
    steps.append(("clf", clf))
    return Pipeline(steps)


def record(approach, model, features_desc, params, cst_desc, res, extra=None):
    row = {"approach": approach, "model": model, "features_desc": features_desc,
           "params": json.dumps(params, sort_keys=True), "monotonic_cst": cst_desc}
    if not res.get("ok"):
        row.update({"cv_mean": np.nan, "cv_std": np.nan, "n_folds": 0,
                    "error": res.get("error")})
    else:
        row.update({k: v for k, v in res.items() if k != "ok"})
    if extra:
        row.update(extra)
    ROWS.append(row)
    return row


def run(approach, model, features_desc, params, cst_desc, make_pipe, data,
        extra=None):
    key = (approach, model, features_desc, json.dumps(params, sort_keys=True), cst_desc)
    if key in _SEEN:
        return None
    _SEEN.add(key)
    d, X, y = data
    res = logo_evaluate(make_pipe, d, X, y, TASK)
    row = record(approach, model, features_desc, params, cst_desc, res, extra)
    # Checkpoint: a long sweep must survive being killed.
    if len(ROWS) % 25 == 0:
        save(CKPT_TAG[0], ROWS)
        print(f"  ... {len(ROWS)} rows, best "
              f"{max([r.get('cv_mean', 0) or 0 for r in ROWS]):.4f}", flush=True)
    return row


# ---------------------------------------------------------------------
# PHASE 1 -- monotonic constraints on HistGB inside OrdinalRegressor
# ---------------------------------------------------------------------
def hgb(features, cst_key, lr, leaves, msl, l2, max_iter=120):
    cst = fz.monotonic_cst(features, cst_key)
    return HistGradientBoostingRegressor(
        learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl,
        l2_regularization=l2, max_iter=max_iter, early_stopping=False,
        monotonic_cst=cst, random_state=RS)


def phase1(data, quick=False):
    """Staged: (A) which constraint set, at a fixed middling HGB; (B) the full
    hyper-parameter grid for the constraint sets that survived stage A.

    Staged rather than a full cross because the box is shared with three other
    agents and one LOGO evaluation costs ~10-20 s here; the full cross would be
    a 7-hour job for information the two stages recover in one.
    """
    mid = [(0.1, 3, 4, 0.0), (0.05, 7, 2, 1.0)]
    csts = list(fz.CST_SETS)

    # --- stage A: constraint set x base, at two fixed HGB settings ---
    for base_name, feats in BASES.items():
        for cst_key in csts:
            if fz.monotonic_cst(feats, cst_key) is None and cst_key != "none":
                continue
            for lr, lv, msl, l2 in mid:
                p_ = dict(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl,
                          l2_regularization=l2, max_iter=120)
                run("monotonic", "OrdReg[HistGBR]", base_name, p_, cst_key,
                    lambda f=feats, c=cst_key, a=lr, b=lv, m=msl, e=l2: build_pipe(
                        OrdinalRegressor(base_estimator=hgb(f, c, a, b, m, e)), f),
                    data, extra={"base": base_name, "groups": "", "stage": "A"})

    # --- stage B: full HGB grid for the best (base, cst) pairs ---
    done = [r for r in ROWS if r["approach"] == "monotonic"
            and np.isfinite(r.get("cv_mean", np.nan))]
    done.sort(key=lambda r: -r["cv_mean"])
    pairs, seen = [], set()
    for r in done:
        k = (r["base"], r["monotonic_cst"])
        if k in seen:
            continue
        seen.add(k)
        pairs.append(k)
        if len(pairs) >= 3:
            break
    # always keep an unconstrained control on the best base
    ctrl = (pairs[0][0], "none")
    if ctrl not in pairs:
        pairs.append(ctrl)
    print(f"[phase1 stage B] pairs={pairs}", flush=True)

    lrs = [0.05, 0.1, 0.2]
    leaves = [2, 3, 7]
    msls = [2, 6]
    l2s = [0.0, 1.0]
    for base_name, cst_key in pairs:
        feats = BASES[base_name]
        for lr, lv, msl, l2 in itertools.product(lrs, leaves, msls, l2s):
            p_ = dict(learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=msl,
                      l2_regularization=l2, max_iter=120)
            run("monotonic", "OrdReg[HistGBR]", base_name, p_, cst_key,
                lambda f=feats, c=cst_key, a=lr, b=lv, m=msl, e=l2: build_pipe(
                    OrdinalRegressor(base_estimator=hgb(f, c, a, b, m, e)), f),
                data, extra={"base": base_name, "groups": "", "stage": "B"})


# ---------------------------------------------------------------------
# PHASE 2 -- engineered feature groups x learners
# ---------------------------------------------------------------------
def learners(features, cst_key="none"):
    """(name, factory, needs_scale) tuples."""
    return [
        ("OrdReg[HistGBR]",
         lambda f=features, c=cst_key: OrdinalRegressor(
             base_estimator=hgb(f, c, 0.06, 3, 4, 0.0)), False),
        ("OrdReg[Ridge]",
         lambda f=features, c=cst_key: OrdinalRegressor(
             base_estimator=Ridge(alpha=1.0)), True),
        ("OrdReg[ExtraTrees]",
         lambda f=features, c=cst_key: OrdinalRegressor(
             base_estimator=ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2,
                                                random_state=RS, n_jobs=1)), False),
        ("RandomForestClf",
         lambda f=features, c=cst_key: RandomForestClassifier(
             n_estimators=500, min_samples_leaf=1, class_weight="balanced",
             random_state=RS, n_jobs=1), False),
    ]


def phase2(data, quick=False):
    base_name = "compact+resid"
    base = BASES[base_name]
    combos = [()] + [(g,) for g in fz.GROUP_NAMES]
    if not quick:
        combos += list(itertools.combinations(fz.GROUP_NAMES, 2))
        combos += [tuple(fz.GROUP_NAMES)]
    for groups in combos:
        feats = base + fz.group_columns(groups)
        desc = f"{base_name}+{'|'.join(groups) if groups else 'none'}"
        for mname, factory, scale in learners(feats):
            run("features", mname, desc, {"groups": list(groups)}, "none",
                lambda fa=factory, f=feats, g=groups, s=scale: build_pipe(
                    fa(), f, g, scale=s),
                data, extra={"base": base_name, "groups": "|".join(groups)})

    # also on the wider physics base, single groups only
    for groups in [()] + [(g,) for g in fz.GROUP_NAMES]:
        feats = BASES["physics+resid"] + fz.group_columns(groups)
        desc = f"physics+resid+{'|'.join(groups) if groups else 'none'}"
        for mname, factory, scale in learners(feats)[:1] + learners(feats)[3:]:
            run("features", mname, desc, {"groups": list(groups)}, "none",
                lambda fa=factory, f=feats, g=groups, s=scale: build_pipe(
                    fa(), f, g, scale=s),
                data, extra={"base": "physics+resid", "groups": "|".join(groups)})


def phase2b(data):
    """Polynomial degree-2 over a compact base, with in-pipeline selection."""
    base = ["SL", "Le", "sigma", "beta", "is_CO2", "sl_residual", "sl_ratio"]
    for k in [5, 8, 12, 20]:
        for sel_name, sel in [
                ("SelectKBest_f", SelectKBest(f_classif, k=k)),
                ("SelectKBest_mi", SelectKBest(
                    lambda X, y: mutual_info_classif(X, y, random_state=RS), k=k))]:
            for mname, factory, scale in learners(base):
                steps = (("poly", PolynomialFeatures(2, include_bias=False)),
                         ("fsel", sel))
                run("poly2", mname, f"poly2({len(base)} base)/{sel_name}k{k}",
                    {"k": k, "selector": sel_name}, "none",
                    lambda fa=factory, st=steps: build_pipe(
                        fa(), base, (), scale=True, extra_steps=st),
                    data, extra={"base": "poly2", "groups": ""})
    # RFE on the poly expansion, tree-driven
    for k in [6, 10, 16]:
        rfe = RFE(RandomForestRegressor(n_estimators=200, random_state=RS, n_jobs=1),
                  n_features_to_select=k, step=0.25)
        for mname, factory, scale in learners(base)[:1] + learners(base)[2:]:
            run("poly2", mname, f"poly2/RFE_rf_k{k}", {"k": k, "selector": "RFE_rf"},
                "none",
                lambda fa=factory, r=rfe: build_pipe(
                    fa(), base, (), scale=True,
                    extra_steps=(("poly", PolynomialFeatures(2, include_bias=False)),
                                 ("fsel", r))),
                data, extra={"base": "poly2", "groups": ""})


# ---------------------------------------------------------------------
# PHASE 3 -- best features x monotonic constraints x tuned HistGB
# ---------------------------------------------------------------------
def phase3(data, top_groups, top_hp, quick=False):
    """Cross the surviving feature groups with the constraint sets again."""
    for base_name in ("compact+resid", "physics+resid"):
        for groups in top_groups:
            feats = BASES[base_name] + fz.group_columns(groups)
            desc = f"{base_name}+{'|'.join(groups) if groups else 'none'}"
            for cst_key in fz.CST_SETS:
                if fz.monotonic_cst(feats, cst_key) is None and cst_key != "none":
                    continue
                for hp in top_hp:
                    lr, lv, msl, l2 = (hp["learning_rate"], hp["max_leaf_nodes"],
                                       hp["min_samples_leaf"], hp["l2_regularization"])
                    run("mono+features", "OrdReg[HistGBR]", desc, hp, cst_key,
                        lambda f=feats, c=cst_key, g=groups: build_pipe(
                            OrdinalRegressor(base_estimator=hgb(f, c, lr, lv, msl, l2)),
                            f, g),
                        data, extra={"base": base_name, "groups": "|".join(groups)})


# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="features")
    ap.add_argument("--seed_csv", default="")
    args = ap.parse_args()

    CKPT_TAG[0] = args.tag
    data = get_data(TASK)
    t0 = time.time()

    if args.phase in ("1", "all"):
        phase1(data, args.quick)
        print(f"[phase1] {len(ROWS)} rows, {time.time()-t0:.0f}s", flush=True)
    if args.phase in ("2", "all"):
        phase2(data, args.quick)
        phase2b(data)
        print(f"[phase2] {len(ROWS)} rows, {time.time()-t0:.0f}s", flush=True)
    if args.phase in ("3", "all"):
        pool = list(ROWS)
        if args.seed_csv:
            import pandas as pd
            for f in args.seed_csv.split(","):
                pool.extend(pd.read_csv(f).to_dict("records"))
        ok = [r for r in pool if r["approach"] == "features"
              and np.isfinite(r.get("cv_mean", np.nan))]
        ok.sort(key=lambda r: -r["cv_mean"])
        seen, top_groups = set(), []
        for r in ok:
            gs = r.get("groups")
            g = tuple(str(gs).split("|")) if isinstance(gs, str) and gs else ()
            g = tuple(x for x in g if x)
            if g in seen:
                continue
            seen.add(g)
            top_groups.append(g)
            if len(top_groups) >= 6:
                break
        if () not in top_groups:
            top_groups.append(())
        mono = [r for r in pool if r["approach"] == "monotonic"
                and np.isfinite(r.get("cv_mean", np.nan))]
        mono.sort(key=lambda r: -r["cv_mean"])
        top_hp, seen_hp = [], set()
        for r in mono:
            p = r["params"]
            if p in seen_hp:
                continue
            seen_hp.add(p)
            top_hp.append(json.loads(p))
            if len(top_hp) >= 5:
                break
        print(f"[phase3] groups={top_groups} hp={top_hp}", flush=True)
        phase3(data, top_groups, top_hp, args.quick)
        print(f"[phase3] {len(ROWS)} rows, {time.time()-t0:.0f}s", flush=True)

    path = save(args.tag, ROWS)
    good = [r for r in ROWS if np.isfinite(r.get("cv_mean", np.nan))]
    good.sort(key=lambda r: -r["cv_mean"])
    print(f"saved {len(ROWS)} rows -> {path}")
    for r in good[:15]:
        print(f"{r['cv_mean']:.4f} +/- {r['cv_std']:.4f}  {r['approach']:14s} "
              f"{r['model']:20s} {r['features_desc']:38s} cst={r['monotonic_cst']:12s} "
              f"{r['params']}")


if __name__ == "__main__":
    main()
