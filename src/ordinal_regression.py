"""
Ordinal regression: treat the regime index as a NUMBER, then cut it into classes.

Classification throws the ordering away and has to spend 93 rows learning six
decision regions. A regressor learns one smooth function of the physics and then
we place five cut points on it. At this sample size that is usually the better
trade, and it makes the monotonicity in S_L easy to express.

Cut points are fitted on the training fold by direct search on the training QWK,
not left at the naive 1.5, 2.5, ... -- with an imbalanced ordinal target the
naive cuts systematically under-predict the rare end classes.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import cohen_kappa_score


class OrdinalRegressor(BaseEstimator, ClassifierMixin):
    def __init__(self, base_estimator=None, tune_cuts: bool = True,
                 n_grid: int = 15):
        self.base_estimator = base_estimator
        self.tune_cuts = tune_cuts
        self.n_grid = n_grid

    def _apply(self, z, cuts):
        return np.searchsorted(cuts, z) + self.classes_.min()

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.classes_ = np.unique(y).astype(int)
        k = len(self.classes_)
        self.reg_ = clone(self.base_estimator).fit(X, y)
        z = np.asarray(self.reg_.predict(X), dtype=float)
        self.cuts_ = np.array([c + 0.5 for c in self.classes_[:-1]], dtype=float)
        if self.tune_cuts and k > 2:
            lo, hi = float(np.min(z)), float(np.max(z))
            if hi - lo > 1e-9:
                grid = np.linspace(lo, hi, self.n_grid)
                cuts = self.cuts_.copy()
                best = self._score(y, self._apply(z, cuts))
                # Coordinate ascent on the cut points, kept sorted.
                for _ in range(2):
                    for j in range(k - 1):
                        for g in grid:
                            trial = cuts.copy()
                            trial[j] = g
                            trial = np.sort(trial)
                            s = self._score(y, self._apply(z, trial))
                            if s > best:
                                best, cuts = s, trial
                self.cuts_ = np.sort(cuts)
        return self

    def _score(self, y_true, y_pred):
        try:
            v = cohen_kappa_score(y_true.astype(int), np.asarray(y_pred, int),
                                  labels=self.classes_, weights="quadratic")
            return v if np.isfinite(v) else -1.0
        except ValueError:
            return -1.0

    def predict(self, X):
        z = np.asarray(self.reg_.predict(X), dtype=float)
        return np.clip(self._apply(z, self.cuts_),
                       self.classes_.min(), self.classes_.max()).astype(int)

    def predict_proba(self, X):
        # Distance-to-cut softmax, so downstream code that wants probabilities
        # gets something monotone and sane rather than a hard one-hot.
        z = np.asarray(self.reg_.predict(X), dtype=float)[:, None]
        centres = np.array([self.classes_], dtype=float)
        d = -np.abs(z - centres)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
