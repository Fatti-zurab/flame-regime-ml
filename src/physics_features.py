"""
Physics-informed features that must be LEARNED, and therefore must be learned
fold-safely.

The project's control model is a two-line formula, critical_SL = a + b*Le +
c*is_CO2, and it ties every classifier we ran. The reason is that it encodes the
paper's actual finding, while the classifiers have to rediscover it from 93
rows. So hand it to them: instead of competing with the formula, start from it.

`PhysicsResidual` fits the critical-SL boundary INSIDE each CV fold and emits

    sl_crit_pred  -- the predicted critical S_L for this mixture's (Le, is_CO2)
    sl_residual   -- S_L - sl_crit_pred   (>0 means "past the boundary")
    sl_ratio      -- S_L / sl_crit_pred

The boundary is fitted at row level with a logistic regression on
(Le, is_CO2, S_L) predicting "regime >= V", then solved for the S_L at which
the log-odds cross zero:

    sl_crit = -(b0 + b_Le*Le + b_CO2*is_CO2) / b_SL

That is the same physics as the block-level rule but needs no block grouping, so
it drops straight into a Pipeline and is refit on every fold's training half.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression


class PhysicsResidual(BaseEstimator, TransformerMixin):
    """Learn the critical-S_L boundary, emit the mixture's distance from it.

    Parameters
    ----------
    threshold : callable
        Maps the task's y to the boolean "is past critical S_L". Task A uses
        y >= 5, task B y >= 3, task C y >= 1.
    """

    def __init__(self, threshold=None, C: float = 1.0):
        self.threshold = threshold
        self.C = C

    @staticmethod
    def _design(X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([X["Le"].to_numpy(),
                                X["is_CO2"].to_numpy(),
                                X["SL"].to_numpy()])

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        y = np.asarray(y)
        hit = self.threshold(y) if self.threshold is not None else (y >= 5)
        hit = np.asarray(hit).astype(int)
        self.degenerate_ = hit.min() == hit.max()
        if self.degenerate_:
            self.fallback_ = float(np.median(X["SL"]))
            return self
        lr = LogisticRegression(C=self.C, max_iter=5000).fit(self._design(X), hit)
        b_le, b_co2, b_sl = lr.coef_[0]
        self.coef_ = {"Le": float(b_le), "is_CO2": float(b_co2), "SL": float(b_sl)}
        self.intercept_ = float(lr.intercept_[0])
        # A degenerate b_SL would blow the division up; guard it.
        self.b_sl_ = float(b_sl) if abs(b_sl) > 1e-6 else 1e-6
        return self

    def _crit(self, X: pd.DataFrame) -> np.ndarray:
        if self.degenerate_:
            return np.full(len(X), self.fallback_)
        num = -(self.intercept_ + self.coef_["Le"] * X["Le"].to_numpy()
                + self.coef_["is_CO2"] * X["is_CO2"].to_numpy())
        return num / self.b_sl_

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        crit = np.clip(self._crit(X), 1.0, 200.0)
        X["sl_crit_pred"] = crit
        X["sl_residual"] = X["SL"].to_numpy() - crit
        X["sl_ratio"] = X["SL"].to_numpy() / crit
        return X


def threshold_for(task_key: str):
    """The 'past critical S_L' predicate for each task's target encoding."""
    return {"A": lambda y: np.asarray(y) >= 5,
            "B": lambda y: np.asarray(y) >= 3,
            "C": lambda y: np.asarray(y) >= 1}[task_key]
