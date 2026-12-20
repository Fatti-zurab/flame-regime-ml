"""
POST-HOC DIAGNOSTIC, NOT A SELECTION STEP.

The Task C search scored 329 configurations by LeaveOneGroupOut CV. Its top
config by CV then did WORSE on the held-out fuel than the incumbent. That
raises a methodological question worth answering directly:

    at n = 93 with 8 blocks, does LOGO CV rank models in the same order the
    held-out fuel does -- at all?

To answer it we evaluate EVERY searched config on the test fuel and correlate
CV score with test score. This is emphatically not model selection: no model is
chosen here, and the reported model remains the one LOGO picked. It is a
measurement of how much the selection procedure can be trusted, and it is the
kind of thing that should be measured once and reported honestly.
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

from config import TABLES
from features import load_raw, build_features
from splits import fuel_holdout
from metrics import ordinal_metrics
from search_common import ALL_COLS, FEATURE_VARIANTS, TASKS, make_pipeline
from evaluate_finalists import rebuild_taskC


def main(csv_path="results/search/taskC.csv", task_key="C"):
    df = build_features(load_raw())
    tr, te = fuel_holdout(df)
    d, t = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    Xtr, Xte = d[ALL_COLS], t[ALL_COLS]
    task = TASKS[task_key]
    ytr, yte = d[task["target"]].to_numpy(), t[task["target"]].to_numpy()

    R = pd.read_csv(csv_path)
    tests = []
    for row in R.itertuples(index=False):
        try:
            est = make_pipeline(rebuild_taskC(row), FEATURE_VARIANTS[row.features],
                                task_key, scale=bool(row.scale))
            est.fit(Xtr, ytr)
            m = ordinal_metrics(yte, est.predict(Xte), ordinal=task["ordinal"],
                                labels=task["labels"])
            tests.append(m[task["metric"]])
        except Exception:
            tests.append(np.nan)
    R["test_metric"] = tests
    R = R.dropna(subset=["test_metric"])
    R.to_csv(TABLES / f"cv_vs_test_task{task_key}.csv", index=False)

    rho, p_s = spearmanr(R.cv_mean, R.test_metric)
    r, p_p = pearsonr(R.cv_mean, R.test_metric)
    top = R.sort_values("cv_mean", ascending=False)
    k = max(1, len(R) // 20)
    print(f"configs evaluated: {len(R)}")
    print(f"Spearman rank corr (LOGO CV vs held-out fuel): rho = {rho:+.3f}  p = {p_s:.3g}")
    print(f"Pearson corr:                                  r   = {r:+.3f}  p = {p_p:.3g}")
    print()
    print(f"mean test metric, ALL configs .............. {R.test_metric.mean():.3f}")
    print(f"mean test metric, top 5% by CV ............. {top.head(k).test_metric.mean():.3f}")
    print(f"mean test metric, bottom 5% by CV .......... {top.tail(k).test_metric.mean():.3f}")
    print(f"best CV config's test metric ............... {top.iloc[0].test_metric:.3f}")
    print(f"best ACHIEVABLE test metric (oracle) ....... {R.test_metric.max():.3f}")
    print()
    print(f"CV score of the best-CV config ............. {top.iloc[0].cv_mean:.3f}")
    print(f"its test score ............................. {top.iloc[0].test_metric:.3f}")
    print(f"optimism of the selected config ............ {top.iloc[0].cv_mean - top.iloc[0].test_metric:+.3f}")
    print(f"\nwrote {TABLES / f'cv_vs_test_task{task_key}.csv'}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
