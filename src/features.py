"""
Feature construction for the flame-regime problem.

Contract
--------
`build_features(df)` returns a NEW dataframe carrying the raw columns plus every
derived physics feature. Feature *selection* is done through the explicit name
lists in FEATURE_SETS -- never via `df.drop(...)`, which silently readmits leaky
columns whenever the schema changes.

Leakage rules (see blueprint sec. 6.2):
  * `fuel` is the split key and is NEVER a feature.
  * `mixture_id` correlates with fuel and regime through table ordering.
  * mole fractions live on fuel-specific scales -> composition set is an
    ABLATION only, expected to hurt cross-fuel transfer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_CSV, G_CM_S2, REGIME_TO_IDX, COARSE_MAP, TEST_FUEL


def load_raw(path=DATA_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert len(df) == 137, f"expected 137 mixtures, got {len(df)}"
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every derived physics feature and the three task targets."""
    out = df.copy()

    # --- thermodynamic / hydrodynamic ---------------------------------
    out["sigma"] = out.rho_u_g_cm3 / out.rho_b_g_cm3          # expansion ratio
    out["gamma"] = 1.0 - out.rho_b_g_cm3 / out.rho_u_g_cm3    # Eqs. (2)-(7)
    out["Tb"] = out.Tb_K
    out["D"] = out.D_cm2_s
    out["SL"] = out.SL_cm_s

    # --- length / velocity scales -------------------------------------
    out["d_flame"] = out.D / out.SL                            # flame thickness
    # Fr = SL^2 / (g d) = SL^3 / (g D)   (Eq. 4)
    out["Fr"] = out.SL**3 / (G_CM_S2 * out.D)
    out["log_Fr"] = np.log10(out.Fr)

    # --- diffusive-thermal --------------------------------------------
    # The paper's own correction term, Eq. (17): (1/2) beta (Le - 1) / Le
    out["beta_Le"] = 0.5 * out.beta * (out.Le - 1.0) / out.Le
    out["L_M"] = out.Ma * out.d_flame                           # Markstein length

    # --- categorical --------------------------------------------------
    out["is_CO2"] = (out.diluent == "CO2").astype(int)
    out["phi"] = out.phi.astype(float)

    # --- targets -------------------------------------------------------
    out["regime_idx"] = out.regime.map(REGIME_TO_IDX)
    out["y_A"] = out.regime_idx                                 # 6-class ordinal
    out["y_B"] = out.regime_idx.map(COARSE_MAP)                 # 3-class coarse
    out["y_C"] = (out.regime_idx >= 5).astype(int)              # binary >= V
    out["split"] = np.where(out.fuel == TEST_FUEL, "TEST", "TRAIN")
    out["block"] = out.fuel + "/" + out.diluent + "/phi" + out.phi.astype(str)
    return out


# ---------------------------------------------------------------------
# Explicit feature name lists.
# ---------------------------------------------------------------------
# Primary set for the tree/ensemble models, which tolerate collinearity.
FEATURES_PHYSICS = [
    "SL", "Le", "beta", "sigma", "gamma", "Tb", "D",
    "phi", "is_CO2", "d_flame", "log_Fr", "beta_Le", "Ma", "L_M",
]

# Same physics, minus the two Ma-derived columns (the 50%-missing fallback).
FEATURES_NO_MA = [f for f in FEATURES_PHYSICS if f not in ("Ma", "L_M")]

# De-collinearised set for logistic regression. Three separate problems have to
# be removed before a signed coefficient can be read as a physical effect:
#
#   1. {Tb, sigma, gamma} are one feature in three costumes (r = 0.94-0.99,
#      since rho_b/rho_u ~ T_u/T_b). Keep `sigma`, the one that appears
#      directly in the Darrieus-Landau growth rate.
#   2. `log_Fr`, `d_flame`, `D` and `SL` span only TWO degrees of freedom, and
#      the dependency is EXACT, not approximate:
#          log_Fr = -3*log10(d_flame) + 2*log10(D) - log10(g)
#      (verified to 1.6e-15). Four columns, rank two -- the coefficients are
#      then arbitrary along the null space. Keep `SL` and `log_Fr`, drop
#      `d_flame` and `D`.
#   3. `D` alone almost perfectly encodes the diluent (N2 ~ 0.20-0.22,
#      CO2 ~ 0.12-0.16 cm^2/s), r(D, is_CO2) = -0.95. Keeping both made the
#      sign of the `is_CO2` coefficient flip with the regularisation strength
#      (+0.17 at C=0.1, -2.82 at C=10) and across LOGO folds -- i.e. the single
#      coefficient we most want to read physically, against Fig. 6, was not
#      identified. Dropping `D` (point 2) fixes this too.
FEATURES_LINEAR = [
    "SL", "Le", "beta", "sigma", "phi", "is_CO2",
    "log_Fr", "beta_Le", "Ma",
]

# Ablation: physics + fuel-specific composition. Expected to HURT transfer.
FEATURES_COMPOSITION = FEATURES_PHYSICS + ["X_fuel", "X_O2", "X_dil"]

# Trivial floor: the single primary control knob.
FEATURES_SL_ONLY = ["SL"]

FEATURE_SETS = {
    "physics": FEATURES_PHYSICS,
    "physics_no_Ma": FEATURES_NO_MA,
    "physics_linear": FEATURES_LINEAR,
    "physics_plus_composition": FEATURES_COMPOSITION,
    "SL_only": FEATURES_SL_ONLY,
}

# Columns that must never reach a model.
FORBIDDEN = {"fuel", "mixture_id", "regime", "regime_idx",
             "y_A", "y_B", "y_C", "split", "block"}


def check_feature_set(names) -> None:
    bad = FORBIDDEN.intersection(names)
    if bad:
        raise ValueError(f"leaky columns in feature set: {sorted(bad)}")


for _name, _cols in FEATURE_SETS.items():
    check_feature_set(_cols)
