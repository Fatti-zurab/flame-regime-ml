"""
Model factory: 2 trivial baselines + 5 named models, each as a full sklearn
Pipeline so that the Markstein imputation happens INSIDE every CV fold.

Pipeline shape
--------------
    MarksteinImputer -> ColumnSelector(feature_set) -> StandardScaler? -> clf

The pipeline is always handed the FULL engineered dataframe; the selector picks
the requested feature list. That keeps the imputer's Eq. (7) predictors
(`gamma`, `beta`, `Le`) available even for feature sets that exclude them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE
from features import FEATURE_SETS
from impute_ma import MarksteinImputer


class BalancedGradientBoosting(GradientBoostingClassifier):
    """GradientBoostingClassifier with `class_weight="balanced"` semantics.

    sklearn's GB has no `class_weight`, so out of the box it would be the only
    model in the lineup optimising an unweighted objective while the tree,
    forest and logistic models all use balanced weights. With regimes I and II
    at 7 and 8 of the 93 training rows, that difference is material, and a
    reader would wrongly attribute it to the algorithm. Computing the same
    balanced weights as `sample_weight` restores the comparison.
    """

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Explicit, order-stable column selection. No `drop`, ever."""

    def __init__(self, columns):
        self.columns = list(columns)

    def fit(self, X, y=None):
        missing = [c for c in self.columns if c not in pd.DataFrame(X).columns]
        if missing:
            raise KeyError(f"missing feature columns: {missing}")
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.columns]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def make_pipeline(clf, feature_set: str, scale: bool) -> Pipeline:
    steps = [("impute_ma", MarksteinImputer()),
             ("select", ColumnSelector(FEATURE_SETS[feature_set]))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


# ---------------------------------------------------------------------
# Model zoo.  Each entry -> (estimator factory, param grid, needs_scaling,
#                            supports_ordinal_wrapper)
# ---------------------------------------------------------------------
def model_zoo(n_classes: int) -> dict:
    rs = RANDOM_STATE
    zoo = {
        # --- trivial floors -------------------------------------------
        "majority": (
            DummyClassifier(strategy="most_frequent"), {}, False, False),
        "SL_stump": (
            DecisionTreeClassifier(max_depth=2, class_weight="balanced",
                                   random_state=rs), {}, False, False),

        # --- 1. decision tree: maximum explainability -------------------
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=rs),
            {"clf__max_depth": [2, 3, 4, 5],
             "clf__min_samples_leaf": [1, 2, 3, 5]},
            False, True),

        # --- 2. logistic regression: signed, interpretable coefficients --
        "logistic": (
            LogisticRegression(max_iter=5000, class_weight="balanced",
                               random_state=rs),
            {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
            True, True),

        # --- 3a. random forest: accuracy workhorse ---------------------
        "random_forest": (
            # "balanced_subsample" recomputes the class weights inside each
            # bootstrap draw. With classes I and II at 7 and 8 rows, individual
            # draws differ enough from the full sample that plain "balanced"
            # (computed once on all of y) is the wrong variant for a bagged
            # ensemble. n_estimators is fixed rather than tuned: at 93 rows the
            # forest has long saturated by 200 trees.
            RandomForestClassifier(n_estimators=200,
                                   class_weight="balanced_subsample",
                                   random_state=rs, n_jobs=1),
            {"clf__max_depth": [3, 6, None],
             "clf__min_samples_leaf": [1, 2],
             "clf__max_features": ["sqrt", 0.5]},
            False, True),

        # --- 3a'. matched control for the MLP --------------------------
        # sklearn's MLPClassifier accepts neither class_weight nor
        # sample_weight, so it is the ONE model that cannot be balanced. That
        # is not a neutral difference: Task A selects and reports on QWK, MAE
        # and accuracy, none of which are class-balanced, and balanced weights
        # push a model to over-predict regimes I and II (7 and 8 of 93 training
        # rows) at a cost to exactly those metrics. Without a control, any MLP
        # win is confounded with the weighting. This forest is identical to the
        # one above except that it is unweighted, so the comparison is matched.
        "random_forest_unweighted": (
            RandomForestClassifier(n_estimators=200, class_weight=None,
                                   random_state=rs, n_jobs=1),
            {"clf__max_depth": [3, 6, None],
             "clf__min_samples_leaf": [1, 2],
             "clf__max_features": ["sqrt", 0.5]},
            False, True),

        # --- 3b. gradient boosting -------------------------------------
        "gradient_boosting": (
            BalancedGradientBoosting(random_state=rs, n_estimators=200),
            # n_estimators and learning_rate trade off along one shrinkage axis,
            # so tuning both wastes the budget. Spend it on the knobs that
            # actually regularise at n=93: leaf size and stochastic subsampling.
            {"clf__learning_rate": [0.03, 0.1],
             "clf__max_depth": [2, 3],
             "clf__min_samples_leaf": [1, 3, 5],
             "clf__subsample": [0.7, 1.0]},
            False, True),

        # --- 4. MLP: explicitly requested; expected to lose at n=93 -----
        "mlp": (
            MLPClassifier(random_state=rs, max_iter=2500, early_stopping=False),
            {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)],
             "clf__alpha": [0.01, 0.1, 1.0],
             "clf__learning_rate_init": [0.01]},
            True, True),
    }
    return zoo


# ---------------------------------------------------------------------
# Model 0 -- the physics baseline. "Did ML beat a two-line formula?"
# ---------------------------------------------------------------------
class CriticalSLRule(BaseEstimator):
    """Fit  critical_SL = a + b*Le + c*is_CO2  on BLOCK-level data, then
    predict `regime >= V` for a mixture iff SL >= predicted critical SL.

    This is the paper's own Fig. 6 relationship, fitted from data. The signs of
    b (positive: higher Le needs a higher SL to destabilise) and c (negative:
    CO2 dilution destabilises at equal Le) are the two qualitative findings of
    Fig. 6, and the model recovers them without ever seeing ethylene.
    """

    def fit(self, df_train: pd.DataFrame):
        blocks = []
        for _, g in df_train.groupby(["fuel", "diluent", "phi"]):
            hit = g.y_A >= 5
            if not hit.any():
                continue
            blocks.append({"Le": g.Le.mean(), "is_CO2": g.is_CO2.iloc[0],
                           "crit": g.SL[hit].min()})
        B = pd.DataFrame(blocks)
        self.blocks_ = B
        self.reg_ = LinearRegression().fit(B[["Le", "is_CO2"]], B.crit)
        self.r2_ = float(self.reg_.score(B[["Le", "is_CO2"]], B.crit))
        self.coef_ = {"Le": float(self.reg_.coef_[0]),
                      "is_CO2": float(self.reg_.coef_[1])}
        self.intercept_ = float(self.reg_.intercept_)
        return self

    def formula(self) -> str:
        # R^2 is IN-SAMPLE on 8 blocks with 3 free parameters; it describes the
        # fit, not the generalisation. The held-out C2H4 critical-SL error is
        # the number that measures generalisation.
        return (f"critical_SL = {self.intercept_:.2f} "
                f"+ {self.coef_['Le']:.2f}*Le "
                f"{self.coef_['is_CO2']:+.2f}*is_CO2   "
                f"(in-sample R^2 = {self.r2_:.3f} on 8 training blocks)")

    def predict_critical_sl(self, df: pd.DataFrame) -> np.ndarray:
        return self.reg_.predict(df[["Le", "is_CO2"]])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Binary: 1 if the mixture is at or above its predicted critical SL."""
        return (df.SL.to_numpy() >= self.predict_critical_sl(df)).astype(int)
