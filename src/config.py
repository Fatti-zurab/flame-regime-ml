"""Central paths and constants. Import this, never hard-code a path."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "flame_regimes_dataset.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
REPORT = ROOT / "report"
for _p in (RESULTS, FIGURES, TABLES, REPORT):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 20200303          # DOI 10.1016/j.combustflame.2020.03.003
G_CM_S2 = 980.0                  # gravitational acceleration, cm/s^2

REGIME_ORDER = ["I", "II", "III", "IV", "V", "VI"]
REGIME_TO_IDX = {r: i + 1 for i, r in enumerate(REGIME_ORDER)}
IDX_TO_REGIME = {i + 1: r for i, r in enumerate(REGIME_ORDER)}

TEST_FUEL = "C2H4"               # held out entirely; never seen in training
TRAIN_FUELS = ("CH4", "C3H8")

# Task B coarse grouping: can a flat flame be stabilised?
COARSE_MAP = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3}
COARSE_NAMES = {1: "no flat flame (I-II)", 2: "flat flame forms (III-IV)",
                3: "complete instability (V-VI)"}

# Experimental resolution of the critical SL measurement, cm/s (paper: +/-1.25)
CRIT_SL_RESOLUTION = 1.25
SL_STEP = 2.5
