"""
Ordinal decomposition wrapper (Frank & Hall).

Regimes I..VI are ORDERED. A plain multinomial classifier throws that away:
predicting IV when the truth is V is a near-miss, predicting I is a disaster,
yet both score as "wrong".

For ordered classes c_1 < ... < c_K we train K-1 binary classifiers for
P(y > c_k), k = 1..K-1, then recombine

    P(y = c_1)   = 1 - P(y > c_1)
    P(y = c_k)   = P(y > c_{k-1}) - P(y > c_k)
    P(y = c_K)   = P(y > c_{K-1})

Monotonicity of the cumulative probabilities is enforced with a running minimum
so the differences can never go negative. Any sklearn classifier works as the
base learner, and the k = 4 sub-model (P(regime > IV) = P(regime >= V)) IS the
Task C model -- exposed as `.critical_sl_estimator_`.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class _Constant:
    """Defensive stand-in for a single-class binary sub-problem.

    Unreachable with the current label sets -- k ranges over classes_[:-1], so
    every threshold has at least one row on each side -- but kept so that a
    future task with a sparser label set degrades instead of raising.
    """

    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


class OrdinalClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base_estimator=None):
        self.base_estimator = base_estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        for k in self.classes_[:-1]:
            yk = (y > k).astype(int)
            if yk.min() == yk.max():
                est = _Constant(yk[0])
            else:
                est = clone(self.base_estimator).fit(X, yk)
            self.estimators_.append(est)
        return self

    @property
    def critical_sl_estimator_(self):
        """The P(regime >= V) sub-model -- the paper's own question (Task C)."""
        for k, est in zip(self.classes_[:-1], self.estimators_):
            if k == 4:
                return est
        return None

    def _cumulative(self, X):
        p = np.column_stack([e.predict_proba(X)[:, 1] for e in self.estimators_])
        return np.minimum.accumulate(p, axis=1)      # enforce P(y>c_k) non-increasing

    def predict_proba(self, X):
        cum = self._cumulative(X)
        n, m = cum.shape
        out = np.empty((n, m + 1))
        out[:, 0] = 1.0 - cum[:, 0]
        for j in range(1, m):
            out[:, j] = cum[:, j - 1] - cum[:, j]
        out[:, m] = cum[:, m - 1]
        return np.clip(out, 1e-12, None) / np.clip(out, 1e-12, None).sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
