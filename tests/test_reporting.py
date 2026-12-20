"""The reporting layer must import and run without a display or a network."""
import importlib
import matplotlib

matplotlib.use("Agg")


def test_reporting_modules_import():
    for m in ["figures", "explain", "make_figures", "make_report",
              "make_slides", "make_artifact", "make_notebooks",
              "run_experiments"]:
        importlib.import_module(m)


def test_pdp_grid_is_physically_consistent(df):
    """SL and Le sweep must carry the derived features with them."""
    import numpy as np
    from config import G_CM_S2
    from explain import physical_pdp_grid
    ref = df.groupby(["fuel", "diluent", "phi"], group_keys=False).head(1)
    G = physical_pdp_grid(ref, [20.0, 30.0], [0.9, 1.4], None)
    assert len(G) == len(ref) * 4
    assert np.allclose(G.d_flame, G.D / G.SL)
    assert np.allclose(G.Fr, G.SL ** 3 / (G_CM_S2 * G.D))
    assert np.allclose(G.beta_Le, 0.5 * G.beta * (G.Le - 1) / G.Le)
    for sl in (20.0, 30.0):
        assert (G[G._sl == sl].SL == sl).all()


def test_notebooks_are_valid(tmp_path):
    import json
    from pathlib import Path
    nbdir = Path(__file__).resolve().parents[1] / "notebooks"
    names = ["01_eda.ipynb", "02_models.ipynb", "03_explainability.ipynb"]
    for n in names:
        nb = json.loads((nbdir / n).read_text())
        assert nb["nbformat"] >= 4
        assert len(nb["cells"]) > 5
