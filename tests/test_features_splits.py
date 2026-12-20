"""Feature construction, leakage guards and the split protocol."""
import numpy as np
import pytest

from config import G_CM_S2, TEST_FUEL
from features import (FEATURE_SETS, FORBIDDEN, check_feature_set,
                      FEATURES_PHYSICS, FEATURES_LINEAR)
from splits import fuel_holdout, block_groups, logo_splits


def test_derived_features_match_their_formulas(df):
    assert np.allclose(df.sigma, df.rho_u_g_cm3 / df.rho_b_g_cm3)
    assert np.allclose(df.gamma, 1 - df.rho_b_g_cm3 / df.rho_u_g_cm3)
    assert np.allclose(df.d_flame, df.D_cm2_s / df.SL_cm_s)
    assert np.allclose(df.Fr, df.SL_cm_s ** 3 / (G_CM_S2 * df.D_cm2_s))
    assert np.allclose(df.beta_Le, 0.5 * df.beta * (df.Le - 1) / df.Le)


def test_targets_are_consistent(df):
    assert df.y_A.between(1, 6).all()
    assert set(df.y_B) <= {1, 2, 3}
    assert (df.y_C == (df.y_A >= 5).astype(int)).all()
    assert (df.y_B == df.y_A.map({1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3})).all()


def test_no_feature_set_contains_a_leaky_column():
    for name, cols in FEATURE_SETS.items():
        check_feature_set(cols)                       # raises on leakage
        assert not FORBIDDEN.intersection(cols), name
        assert "fuel" not in cols and "mixture_id" not in cols


def test_linear_set_drops_the_collinear_duplicates():
    """Only ONE of {Tb, sigma, gamma} may reach the logistic regression."""
    present = {c for c in ("Tb", "sigma", "gamma") if c in FEATURES_LINEAR}
    assert len(present) == 1


def test_composition_is_ablation_only():
    for c in ("X_fuel", "X_O2", "X_dil"):
        assert c not in FEATURES_PHYSICS
        assert c in FEATURE_SETS["physics_plus_composition"]


def test_cross_fuel_split_is_clean(df):
    tr, te = fuel_holdout(df)
    assert len(tr) == 93 and len(te) == 44
    assert set(df.fuel.iloc[tr]) == {"CH4", "C3H8"}
    assert set(df.fuel.iloc[te]) == {TEST_FUEL}
    assert not set(tr) & set(te)
    assert len(set(tr) | set(te)) == len(df)


def test_logo_gives_eight_folds_and_never_splits_a_block(df):
    tr, _ = fuel_holdout(df)
    d = df.iloc[tr].reset_index(drop=True)
    groups = block_groups(d)
    assert len(np.unique(groups)) == 8
    folds = list(logo_splits(d))
    assert len(folds) == 8
    for fit_i, val_i in folds:
        assert len(np.unique(groups[val_i])) == 1          # one whole block out
        assert not set(groups[fit_i]) & set(groups[val_i])  # and never in train


def test_logo_beats_random_kfold_on_optimism(df):
    """Random K-fold must look better than LOGO -- that is the leak we avoid."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, KFold
    from config import RANDOM_STATE
    tr, _ = fuel_holdout(df)
    d = df.iloc[tr].reset_index(drop=True)
    X, y = d[FEATURES_PHYSICS].drop(columns=["Ma", "L_M"]), d.y_A
    rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    kf = cross_val_score(rf, X, y, cv=KFold(5, shuffle=True,
                                            random_state=RANDOM_STATE)).mean()
    logo = np.mean([rf.fit(X.iloc[a], y.iloc[a]).score(X.iloc[b], y.iloc[b])
                    for a, b in logo_splits(d)])
    assert kf > logo, (kf, logo)


def test_linear_feature_set_is_full_rank_and_not_degenerate(df):
    """The logistic feature set must be identified.

    Regression test for two real defects: (a) log_Fr, d_flame, D and SL span
    only two degrees of freedom via the EXACT identity
    log_Fr = -3*log10(d_flame) + 2*log10(D) - log10(g), which leaves the
    coefficients arbitrary along the null space; (b) r(D, is_CO2) = -0.95 made
    the sign of the is_CO2 coefficient flip with the regularisation strength.
    """
    from features import FEATURES_LINEAR
    tr = df[df.split == "TRAIN"]
    X = tr[FEATURES_LINEAR].copy()
    X["Ma"] = X["Ma"].fillna(X["Ma"].median())
    Xs = ((X - X.mean()) / X.std()).to_numpy()
    assert np.linalg.matrix_rank(Xs) == Xs.shape[1], "linear set is rank-deficient"
    vif = np.diag(np.linalg.inv(np.corrcoef(Xs.T)))
    worst = dict(zip(FEATURES_LINEAR, vif))
    assert max(vif) < 40, f"severe multicollinearity remains: {worst}"


def test_exact_froude_identity_is_why_D_and_d_flame_are_dropped(df):
    """Document the dependency the linear set exists to avoid."""
    from config import G_CM_S2
    lhs = df.log_Fr
    rhs = -3 * np.log10(df.d_flame) + 2 * np.log10(df.D) - np.log10(G_CM_S2)
    assert np.abs(lhs - rhs).max() < 1e-12          # exact, not approximate
    from features import FEATURES_LINEAR
    assert "d_flame" not in FEATURES_LINEAR and "D" not in FEATURES_LINEAR
