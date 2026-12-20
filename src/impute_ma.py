"""
Fold-safe Markstein-number imputer.

Ma is tabulated for only 68 of the 137 mixtures. Eq. (7) of the paper gives

    Ma = J/gamma - (1/2) beta (Le - 1) I2

i.e. Ma is essentially an affine function of 1/gamma and beta(Le-1). We fit

    Ma ~ a + b*(1/gamma) + c*beta*(Le-1)

on the rows that HAVE Ma, using only the rows visible in the current fit call,
and predict the rest. Because it is an sklearn transformer sitting inside the
pipeline, `fit` only ever sees the training half of a CV fold -- no leakage.

Median imputation is deliberately NOT offered: it destroys the Le dependence
that is the entire point of the feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression


def _design(X: pd.DataFrame) -> np.ndarray:
    """[1/gamma, beta*(Le-1)] -- the two terms of Eq. (7)."""
    return np.column_stack([1.0 / X["gamma"].to_numpy(),
                            (X["beta"] * (X["Le"] - 1.0)).to_numpy()])


class MarksteinImputer(BaseEstimator, TransformerMixin):
    """DataFrame in / DataFrame out. Fills `Ma`, then recomputes `L_M`.

    Parameters
    ----------
    strategy : {"physics", "drop"}
        "physics" -> Eq. (7) regression imputation (default).
        "drop"    -> leave Ma as NaN-free zero and let the caller exclude it
                     (used by the `physics_no_Ma` ablation, where Ma/L_M are
                     not in the selected feature list anyway).
    """

    def __init__(self, strategy: str = "physics"):
        self.strategy = strategy

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        known = X["Ma"].notna().to_numpy()
        self.n_known_ = int(known.sum())
        self.fallback_ = float(np.nanmedian(X["Ma"])) if self.n_known_ else 0.0
        if self.strategy == "physics" and self.n_known_ >= 5:
            self.reg_ = LinearRegression().fit(_design(X[known]), X["Ma"][known])
            self.r2_ = float(self.reg_.score(_design(X[known]), X["Ma"][known]))
            self.coef_ = dict(zip(["inv_gamma", "beta_Le_m1"], self.reg_.coef_))
            self.intercept_ = float(self.reg_.intercept_)
        else:
            self.reg_ = None
            self.r2_ = float("nan")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X).copy()
        miss = X["Ma"].isna().to_numpy()
        if miss.any():
            if self.reg_ is not None:
                X.loc[miss, "Ma"] = self.reg_.predict(_design(X[miss]))
            else:
                X.loc[miss, "Ma"] = self.fallback_
        X["Ma_imputed"] = miss.astype(int)
        if "d_flame" in X:
            X["L_M"] = X["Ma"] * X["d_flame"]           # recompute after filling
        return X

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else []
        return np.asarray(names + ["Ma_imputed"], dtype=object)
