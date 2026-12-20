"""Dataset integrity: the physics checks, expressed as assertions."""
import numpy as np
import pandas as pd
import pytest

from config import REGIME_ORDER

MW = {"CH4": 16.043, "C2H4": 28.054, "C3H8": 44.097,
      "O2": 31.999, "N2": 28.014, "CO2": 44.009}
STOICH = {"CH4": 1 / 2, "C2H4": 1 / 3, "C3H8": 1 / 5}


def test_shape_and_schema(raw):
    assert len(raw) == 137
    for col in ["mixture_id", "fuel", "diluent", "phi", "SL_cm_s", "Le",
                "regime", "beta", "Tb_K", "rho_u_g_cm3", "rho_b_g_cm3"]:
        assert col in raw.columns
    assert raw.mixture_id.is_unique


def test_mole_fractions_sum_to_one(raw):
    s = raw.X_fuel + raw.X_O2 + raw.X_dil
    assert np.abs(s - 1.0).max() < 0.0025


def test_phi_recovered_from_composition(raw):
    phi_calc = (raw.X_fuel / raw.X_O2) / raw.fuel.map(STOICH)
    assert np.abs(phi_calc - raw.phi).max() < 0.035


def test_ideal_gas_density(raw):
    R, P, Tu = 8.314462, 101325.0, 298.0
    mw = (raw.X_fuel * raw.fuel.map(MW) + raw.X_O2 * MW["O2"]
          + raw.X_dil * raw.diluent.map(MW))
    rho = P * (mw / 1000.0) / (R * Tu) / 1000.0
    assert (np.abs(rho - raw.rho_u_g_cm3) / raw.rho_u_g_cm3).max() < 0.02


def test_sl_monotone_within_block(raw):
    for _, g in raw.groupby(["fuel", "diluent", "phi"]):
        assert g.SL_cm_s.is_monotonic_increasing


def test_le_near_constant_within_block(raw):
    spread = raw.groupby(["fuel", "diluent", "phi"]).Le.agg(
        lambda x: (x.max() - x.min()) / x.mean())
    assert spread.max() < 0.10


def test_regime_labels_valid(raw):
    assert set(raw.regime) <= set(REGIME_ORDER)


def test_twelve_blocks_and_expected_Le(raw):
    """The 12 block-mean Le values must reproduce the paper's Fig. 5 axis."""
    means = sorted(raw.groupby(["fuel", "diluent", "phi"]).Le.mean().round(2))
    expected = sorted([0.96, 1.11, 0.76, 0.89, 1.34, 1.06, 1.05, 0.80,
                       1.86, 1.03, 1.49, 0.78])
    assert len(means) == 12
    assert np.allclose(means, expected, atol=0.02)


def test_experimental_critical_sl_matches_blueprint(df):
    expected = {
        ("CH4", "CO2", 0.8): 17.5, ("CH4", "CO2", 1.2): 20.0,
        ("CH4", "N2", 0.8): 32.5, ("CH4", "N2", 1.2): 37.5,
        ("C2H4", "CO2", 1.2): 17.5, ("C2H4", "CO2", 0.8): 22.5,
        ("C2H4", "N2", 1.2): 30.0, ("C2H4", "N2", 0.8): 37.5,
        ("C3H8", "CO2", 1.2): 12.5, ("C3H8", "N2", 1.2): 25.0,
        ("C3H8", "CO2", 0.8): 22.5, ("C3H8", "N2", 0.8): 40.0,
    }
    for key, g in df.groupby(["fuel", "diluent", "phi"]):
        hit = g.y_A >= 5
        assert hit.any(), key
        assert g.SL[hit].min() == pytest.approx(expected[key])


def test_class_distribution(df):
    tab = pd.crosstab(df.regime, df.split).reindex(REGIME_ORDER)
    assert tab["TRAIN"].tolist() == [7, 8, 13, 22, 21, 22]
    assert tab["TEST"].tolist() == [4, 5, 10, 8, 13, 4]


def test_known_non_monotonic_blocks(df):
    """The three high-Le blocks where regime III reappears above regime IV."""
    offenders = []
    for _, g in df.groupby(["fuel", "diluent", "phi"]):
        g = g.sort_values("SL")
        d = g.y_A.diff()
        offenders += g.loc[d < 0, "mixture_id"].tolist()
    assert sorted(offenders) == [58, 101, 124]


def test_typo_detector_is_clean_and_actually_detects_typos(raw, tmp_path):
    """The smoothness scan must find nothing on the real table, and must still
    catch a planted single-digit typo."""
    import subprocess, sys
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src" / "validate_dataset.py"
    out = subprocess.run([sys.executable, str(src)], capture_output=True,
                         text=True).stdout
    assert "no spikes found" in out
    assert "ALL PHYSICS CHECKS PASSED" in out

    # Plant a typo (Tb 1918 -> 1018, a single leading digit) and confirm the
    # same detector logic flags it.
    import numpy as np
    g = raw[(raw.fuel == "CH4") & (raw.diluent == "N2")
            & (raw.phi == 1.2)].sort_values("SL_cm_s")
    v = g.Tb_K.to_numpy(dtype=float).copy()
    x = g.SL_cm_s.to_numpy(dtype=float)
    v[1] = 1018.0
    slope = np.diff(v) / np.diff(x)
    curv = np.abs(np.diff(slope) / (x[2:] - x[:-2]))
    scale = np.median(np.abs(np.diff(g.Tb_K.to_numpy(dtype=float))
                             / np.diff(x))) / np.median(np.diff(x))
    assert (curv > 8 * scale).any()
