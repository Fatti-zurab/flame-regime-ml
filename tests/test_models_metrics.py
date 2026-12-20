"""Ordinal wrapper, fold-safe imputation, metrics and the physics baseline."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE, SL_STEP
from features import FEATURE_SETS
from impute_ma import MarksteinImputer
from metrics import (ordinal_metrics, critical_sl_from_labels,
                     critical_sl_table, critical_sl_summary)
from models import ColumnSelector, CriticalSLRule, make_pipeline, model_zoo
from ordinal import OrdinalClassifier
from splits import fuel_holdout, logo_splits


HELPER = ["gamma", "beta", "Le", "d_flame"]


def _X(df):
    cols = sorted(set(sum(FEATURE_SETS.values(), [])) | set(HELPER))
    return df[cols]


# ---------------- ordinal wrapper ----------------
def test_ordinal_probabilities_are_valid_and_monotone():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = np.digitize(X[:, 0], [-1, -0.3, 0.3, 1]) + 1          # ordered 1..5
    m = OrdinalClassifier(LogisticRegression(max_iter=2000)).fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (120, len(np.unique(y)))
    assert np.allclose(P.sum(1), 1.0)
    assert (P >= 0).all()
    cum = m._cumulative(X)
    assert (np.diff(cum, axis=1) <= 1e-12).all()               # non-increasing
    assert set(m.predict(X)) <= set(np.unique(y))


def test_ordinal_exposes_the_task_C_submodel(df):
    tr, _ = fuel_holdout(df)
    d = df.iloc[tr]
    m = OrdinalClassifier(DecisionTreeClassifier(max_depth=3,
                                                 random_state=RANDOM_STATE))
    m.fit(_X(d).drop(columns=["Ma", "L_M"]), d.y_A)
    assert len(m.estimators_) == 5                              # K-1 binaries
    assert m.critical_sl_estimator_ is not None                 # P(regime >= V)


def test_ordinal_handles_single_class_subproblem():
    X = np.random.default_rng(1).normal(size=(30, 2))
    y = np.array([1] * 15 + [2] * 15)
    m = OrdinalClassifier(LogisticRegression()).fit(X, y)
    assert np.allclose(m.predict_proba(X).sum(1), 1.0)


# ---------------- Markstein imputation ----------------
def test_imputer_recovers_eq7_structure(df):
    X = _X(df)
    imp = MarksteinImputer().fit(X)
    assert imp.n_known_ == 68
    assert imp.r2_ > 0.5
    out = imp.transform(X)
    assert out.Ma.notna().all()
    assert out.Ma_imputed.sum() == 137 - 68
    assert np.allclose(out.L_M, out.Ma * out.d_flame)


def test_imputer_leaves_known_values_untouched(df):
    X = _X(df)
    out = MarksteinImputer().fit(X).transform(X)
    known = X.Ma.notna()
    assert np.allclose(out.Ma[known], X.Ma[known])


def test_imputer_is_fold_safe(df):
    """Fitting on a fold must not depend on rows outside that fold."""
    tr, _ = fuel_holdout(df)
    d = df.iloc[tr].reset_index(drop=True)
    X = _X(d)
    fit_i, _ = next(iter(logo_splits(d)))
    a = MarksteinImputer().fit(X.iloc[fit_i])
    b = MarksteinImputer().fit(X.iloc[fit_i])
    assert a.coef_ == b.coef_
    full = MarksteinImputer().fit(X)
    assert a.coef_ != full.coef_          # genuinely uses only the fold's rows


def test_pipeline_imputes_inside_the_fold(df):
    """The imputer is step 0 of every pipeline, so CV cannot leak through Ma."""
    pipe = make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE),
                         "physics", scale=False)
    assert list(pipe.named_steps)[0] == "impute_ma"
    tr, _ = fuel_holdout(df)
    d = df.iloc[tr].reset_index(drop=True)
    pipe.fit(_X(d), d.y_A)
    assert pipe.predict(_X(d)).shape == (len(d),)


# ---------------- column selector ----------------
def test_column_selector_is_explicit_and_ordered(df):
    cols = FEATURE_SETS["physics_linear"]
    out = ColumnSelector(cols).fit_transform(_X(df).assign(Ma=1.0))
    assert list(out.columns) == cols


def test_column_selector_rejects_missing_columns(df):
    with pytest.raises(KeyError):
        ColumnSelector(["not_a_feature"]).fit(_X(df))


# ---------------- metrics ----------------
def test_ordinal_metrics_on_a_known_case():
    m = ordinal_metrics([1, 2, 3, 4], [1, 2, 3, 5])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["mae"] == pytest.approx(0.25)
    assert m["off_by_one"] == pytest.approx(1.0)


def test_mae_punishes_distant_errors_more_than_adjacent_ones():
    near = ordinal_metrics([5, 5, 5], [4, 4, 4])
    far = ordinal_metrics([5, 5, 5], [1, 1, 1])
    assert near["accuracy"] == far["accuracy"] == 0.0     # accuracy cannot tell
    assert near["mae"] < far["mae"]                        # the ordinal metric can


def test_critical_sl_from_labels():
    sl = np.array([10, 12.5, 15, 17.5])
    assert critical_sl_from_labels(sl, [3, 4, 5, 6]) == 15.0
    assert np.isnan(critical_sl_from_labels(sl, [1, 2, 3, 4]))


def test_critical_sl_table_reproduces_truth_for_perfect_predictions(df):
    te = df[df.split == "TEST"]
    tab = critical_sl_table(te, te.y_A)
    assert (tab.abs_error == 0).all()
    s = critical_sl_summary(tab)
    assert s["crit_SL_MAE"] == 0.0 and s["n_blocks_censored"] == 0


def test_critical_sl_censoring_is_penalised(df):
    """A model that never predicts regime >= V must not escape the metric."""
    te = df[df.split == "TEST"]
    tab = critical_sl_table(te, np.ones(len(te)))
    assert tab.censored.all()
    assert tab.abs_error.isna().all()
    assert (tab.abs_error_censored > 0).all()
    assert critical_sl_summary(tab)["crit_SL_MAE"] > SL_STEP


# ---------------- physics baseline ----------------
def test_physics_baseline_recovers_fig6_signs(df):
    tr, _ = fuel_holdout(df)
    rule = CriticalSLRule().fit(df.iloc[tr])
    assert rule.coef_["Le"] > 0        # higher Le -> higher critical SL
    assert rule.coef_["is_CO2"] < 0    # CO2 destabilises at equal Le
    assert rule.r2_ > 0.7
    assert len(rule.blocks_) == 8      # fitted on training blocks only


def test_physics_baseline_generalises_to_ethylene(df):
    tr, te = fuel_holdout(df)
    rule = CriticalSLRule().fit(df.iloc[tr])
    tab = critical_sl_table(df.iloc[te], np.where(rule.predict(df.iloc[te]) == 1, 5, 1))
    assert tab.abs_error_censored.mean() < 4.0     # blueprint measured 2.38 cm/s


# ---------------- zoo wiring ----------------
def test_every_model_fits_and_predicts(df):
    tr, te = fuel_holdout(df)
    d, t = df.iloc[tr], df.iloc[te]
    for name, (clf, grid, scale, ord_ok) in model_zoo(6).items():
        fs = "SL_only" if name in ("majority", "SL_stump") else "physics"
        pipe = make_pipeline(clf, fs, scale).fit(_X(d), d.y_A)
        p = pipe.predict(_X(t))
        assert p.shape == (len(t),)
        assert set(np.unique(p)) <= set(range(1, 7))


# ---------------- end-to-end protocol guard ----------------
def test_no_test_fuel_row_ever_reaches_a_fitted_model(df, monkeypatch):
    """Regression guard: the C2H4 rows must never appear in any fit call."""
    seen = []
    tr, te = fuel_holdout(df)
    d = df.iloc[tr].reset_index(drop=True)
    pipe = make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE),
                         "physics", scale=False)
    for fit_i, val_i in logo_splits(d):
        pipe.fit(_X(d).iloc[fit_i], d.y_A.iloc[fit_i])
        seen += d.fuel.iloc[fit_i].unique().tolist()
    assert "C2H4" not in set(seen)


# ---------------- fixes from the parallel code review ----------------
def test_qwk_uses_the_full_label_set_not_the_observed_one():
    """Regression test for a real selection bug.

    Without `labels`, sklearn builds the quadratic weight matrix from the
    labels observed in the fold and measures POSITIONAL distance. Every LOGO
    block holds only 4-6 of the 6 regimes, so this silently distorted the CV
    metric that chose the hyperparameters.
    """
    y_true = [1, 1, 3, 3, 4, 4, 5, 5]
    y_pred = [1, 3, 3, 4, 4, 5, 5, 1]
    with_labels = ordinal_metrics(y_true, y_pred, labels=[1, 2, 3, 4, 5, 6])["qwk"]
    from sklearn.metrics import cohen_kappa_score
    without = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    assert with_labels != pytest.approx(without)      # the bug was real
    # And the distance really is regime distance now:
    far = ordinal_metrics([1, 6], [6, 1], labels=[1, 2, 3, 4, 5, 6])["qwk"]
    near = ordinal_metrics([1, 6], [2, 5], labels=[1, 2, 3, 4, 5, 6])["qwk"]
    assert near > far


def test_qwk_never_returns_nan_into_model_selection():
    """cohen_kappa_score returns NaN (without raising) for a constant vector;
    np.argmax would then happily select it."""
    m = ordinal_metrics([3, 3, 3], [3, 3, 3], labels=[1, 2, 3, 4, 5, 6])
    assert np.isfinite(m["qwk"])


def test_gradient_boosting_is_class_balanced_like_the_others():
    """GB has no class_weight, so without this it would be the only tree model
    optimising an unweighted objective -- a difference a reader would wrongly
    attribute to the algorithm."""
    from models import BalancedGradientBoosting
    from sklearn.utils.class_weight import compute_sample_weight
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = np.array([1] * 70 + [2] * 10)
    balanced = BalancedGradientBoosting(random_state=0, n_estimators=30).fit(X, y)
    plain = BalancedGradientBoosting(random_state=0, n_estimators=30).fit(
        X, y, sample_weight=np.ones(len(y)))
    assert not np.array_equal(balanced.predict(X), plain.predict(X))
    w = compute_sample_weight("balanced", y)
    assert w[y == 2].sum() == pytest.approx(w[y == 1].sum())


def test_unweighted_forest_control_exists_for_the_mlp_comparison(df):
    """The MLP cannot take class weights. Without a matched unweighted control
    any MLP win is confounded with the weighting."""
    zoo = model_zoo(6)
    assert "random_forest_unweighted" in zoo
    assert zoo["random_forest_unweighted"][0].class_weight is None
    assert zoo["random_forest"][0].class_weight == "balanced_subsample"


def test_critical_sl_summary_reports_censoring_alongside_the_mae(df):
    """The censored surrogate is a conservative penalty, so the block counts
    must travel with the headline number."""
    te = df[df.split == "TEST"]
    s = critical_sl_summary(critical_sl_table(te, np.ones(len(te))))
    assert s["n_blocks_censored"] == 4 and s["n_blocks_fired"] == 0
    s2 = critical_sl_summary(critical_sl_table(te, te.y_A))
    assert s2["n_blocks_censored"] == 0 and s2["n_blocks_fired"] == 4
    assert "crit_SL_MAE_fired_blocks_only" in s2
