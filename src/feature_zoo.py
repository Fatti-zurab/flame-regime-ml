"""
Candidate engineered features for the flame-regime search, plus the machinery
that lets a search cross feature GROUPS with monotonic constraints.

Everything here is a DETERMINISTIC algebraic transform of columns that already
exist on the dataframe by the time the transformer runs (raw physics + the
fold-safe `sl_residual` / `sl_ratio` / `sl_crit_pred` emitted by
`PhysicsResidual`). Nothing is fitted, so nothing can leak: the transformer is
still placed inside the pipeline, after MarksteinImputer and PhysicsResidual,
so it sees imputed Ma and fold-local residuals.

MONOTONE_DIR gives the sign of the physically-expected monotone relation
between a feature and the regime index (task A, 1..6):

  * S_L is the primary driver -- instability grows with S_L            (+1)
  * the critical S_L rises with Le, so at fixed S_L a higher Le is more
    stable                                                              (-1)
  * `sl_residual` = S_L - S_L,crit is "how far past the boundary"       (+1)
  * `sl_crit_pred` is the boundary itself: higher boundary, more stable (-1)

Only features whose sign follows from that chain are listed; everything else is
left free (0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

G_CM_S2 = 980.0


def _dl_omega(sigma: np.ndarray) -> np.ndarray:
    """Darrieus-Landau dimensionless growth factor.

    omega(sigma) = sigma/(sigma+1) * ( sqrt(1 + (sigma^2 - 1)/sigma) - 1 )

    The standard DL result: the growth rate of a hydrodynamically unstable
    flat flame is omega(sigma) * S_L * k. It is monotonically increasing in
    the expansion ratio sigma and vanishes as sigma -> 1.
    """
    s = np.asarray(sigma, dtype=float)
    return s / (s + 1.0) * (np.sqrt(1.0 + (s**2 - 1.0) / s) - 1.0)


# ---------------------------------------------------------------------
# Feature groups. name -> callable(DataFrame) -> ndarray
# ---------------------------------------------------------------------
GROUPS: dict[str, dict] = {

    # Plain products / ratios of the two knobs the paper actually varies.
    "inter": {
        "SL_x_Le":      lambda X: X.SL * X.Le,
        "SL_over_Le":   lambda X: X.SL / X.Le,
        "SL_x_betaLe":  lambda X: X.SL * X.beta_Le,
        "SL_x_CO2":     lambda X: X.SL * X.is_CO2,
        "Le_x_CO2":     lambda X: X.Le * X.is_CO2,
        "sigma_x_SL":   lambda X: X.sigma * X.SL,
        "SL_over_sigma": lambda X: X.SL / X.sigma,
    },

    # Curvature in S_L alone: the regime ladder is not linear in S_L.
    "nonlin": {
        "log_SL":  lambda X: np.log(X.SL),
        "SL_sq":   lambda X: X.SL**2,
        "sqrt_SL": lambda X: np.sqrt(X.SL),
    },

    # Dimensionless / physics-flavoured combinations.
    "phys": {
        "SL_over_dflame": lambda X: X.SL / X.d_flame,        # 1/tau_flame
        "beta_Lem1":      lambda X: X.beta * (X.Le - 1.0),   # DT stability param
        "Lem1_over_Le":   lambda X: (X.Le - 1.0) / X.Le,
        "sigma_over_Le":  lambda X: X.sigma / X.Le,
        "Ma_x_beta":      lambda X: X.Ma * X.beta,
        "Fr_x_Le":        lambda X: (X.SL**3 / (G_CM_S2 * X.D)) * X.Le,
        "SL_gamma":       lambda X: X.SL * (1.0 - 1.0 / X.sigma),
        "exp_work":       lambda X: X.sigma * (X.sigma - 1.0),
    },

    # Darrieus-Landau growth proxies. omega_DL * S_L / d_flame is the growth
    # rate at the cutoff-ish wavenumber; gravity enters through Fr.
    "dl": {
        "dl_omega":     lambda X: _dl_omega(X.sigma),
        "dl_growth":    lambda X: _dl_omega(X.sigma) * X.SL / X.d_flame,
        "dl_over_grav": lambda X: _dl_omega(X.sigma) * X.SL**3 / (G_CM_S2 * X.D),
        "dl_minus_dt":  lambda X: _dl_omega(X.sigma) - X.beta_Le,
        "dl_x_Lem1":    lambda X: _dl_omega(X.sigma) * (1.0 - X.beta_Le),
    },

    # Interactions built on the fold-safe learned residual.
    "resid_inter": {
        "resid_x_Le":     lambda X: X.sl_residual * X.Le,
        "resid_over_crit": lambda X: X.sl_residual / X.sl_crit_pred,
        "resid_x_CO2":    lambda X: X.sl_residual * X.is_CO2,
        "log_ratio":      lambda X: np.log(np.clip(X.sl_ratio, 1e-6, None)),
        "resid_sq":       lambda X: np.sign(X.sl_residual) * X.sl_residual**2,
    },
}

GROUP_NAMES = list(GROUPS)


def group_columns(groups) -> list[str]:
    out = []
    for g in groups:
        out.extend(GROUPS[g])
    return out


# ---------------------------------------------------------------------
# Physically-signed monotone directions (task A regime index).
# ---------------------------------------------------------------------
MONOTONE_DIR: dict[str, int] = {
    # base columns
    "SL": +1,
    "Le": -1,
    "sl_residual": +1,
    "sl_ratio": +1,
    "sl_crit_pred": -1,
    # engineered, sign inherited from the chain above
    "log_SL": +1,
    "SL_sq": +1,
    "sqrt_SL": +1,
    "SL_over_Le": +1,
    "SL_gamma": +1,
    "SL_over_dflame": +1,
    "dl_growth": +1,
    "dl_over_grav": +1,
    "log_ratio": +1,
    "resid_sq": +1,
    "resid_over_crit": +1,
}

# Named constraint recipes: which of the above signs to actually impose.
CST_SETS: dict[str, set[str]] = {
    "none":        set(),
    "SL":          {"SL"},
    "Le":          {"Le"},
    "SL+Le":       {"SL", "Le"},
    "resid":       {"sl_residual", "sl_ratio"},
    "SL+resid":    {"SL", "sl_residual", "sl_ratio"},
    "SL+Le+resid": {"SL", "Le", "sl_residual", "sl_ratio"},
    "full":        set(MONOTONE_DIR),           # everything we can sign
}


def monotonic_cst(features, cst_key: str):
    """Array of +1/-1/0 aligned with `features`, or None when unconstrained."""
    allowed = CST_SETS[cst_key]
    if not allowed:
        return None
    cst = [MONOTONE_DIR.get(f, 0) if f in allowed else 0 for f in features]
    return np.asarray(cst, dtype=int) if any(cst) else None


class FeatureZoo(BaseEstimator, TransformerMixin):
    """Append the engineered columns belonging to `groups`. Stateless."""

    def __init__(self, groups=()):
        self.groups = tuple(groups)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for g in self.groups:
            for name, fn in GROUPS[g].items():
                v = np.asarray(fn(X), dtype=float)
                X[name] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        return X


# ---------------------------------------------------------------------
# Speed: a drop-in OrdinalRegressor whose cut search is numerically
# identical but ~50x faster.
# ---------------------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from ordinal_regression import OrdinalRegressor  # noqa: E402


class FastOrdinalRegressor(OrdinalRegressor):
    """`OrdinalRegressor` with a vectorised quadratic-kappa in the cut search.

    The stock class calls `sklearn.metrics.cohen_kappa_score` ~3600 times per
    fit, which costs ~4 s and dominates the whole sweep. This subclass changes
    NOTHING about the algorithm -- same coordinate ascent, same grid, same
    strict-improvement tie-breaking -- it only computes the same kappa from a
    bincount confusion matrix. Verified to reproduce the parent's `cuts_` and
    `predict` exactly (see tests in the search script).
    """

    def _score(self, y_true, y_pred):
        cls = self.classes_
        k = len(cls)
        lo = int(cls.min())
        t = np.asarray(y_true, dtype=int) - lo
        p = np.clip(np.asarray(y_pred, dtype=int) - lo, 0, k - 1)
        n = len(t)
        O = np.bincount(t * k + p, minlength=k * k).reshape(k, k).astype(float)
        ht = np.bincount(t, minlength=k).astype(float)
        hp = np.bincount(p, minlength=k).astype(float)
        E = np.outer(ht, hp) / n
        i = np.arange(k)
        w = (i[:, None] - i[None, :]) ** 2
        den = float((w * E).sum())
        if den == 0.0:
            return -1.0
        v = 1.0 - float((w * O).sum()) / den
        return v if np.isfinite(v) else -1.0
