"""
Metrics. Accuracy alone badly misrepresents an ordinal problem with 6 classes
and 44 test rows, so every model reports the full battery.

  accuracy, macro-F1        -- macro matters: regimes I and II are rare
  MAE (regime units)        -- the ordinal error
  off-by-one accuracy       -- |pred - true| <= 1
  QWK                       -- quadratic weighted kappa, standard ordinal score
  critical-SL error (cm/s)  -- THE headline number: per held-out block, the
                               lowest SL at which the model says regime >= V,
                               against the experimental value. Directly
                               comparable to the paper's Figs. 10-12 and to its
                               experimental resolution of +/-1.25 cm/s.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix)

from config import SL_STEP


def ordinal_metrics(y_true, y_pred, ordinal: bool = True, labels=None) -> dict:
    """Metrics for one (y_true, y_pred) pair.

    `labels` MUST be passed for every cross-validation fold. Without it sklearn
    builds the quadratic weight matrix from the labels actually observed in the
    fold and measures POSITIONAL distance, not regime distance: a LOGO block
    holding only regimes {I, III, IV, V} would score a I->III error as distance
    1, identical to III->IV. Every LOGO block here contains only 4-6 of the 6
    regimes, so omitting `labels` silently injects noise into model selection.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels,
                             zero_division=0),
    }
    if ordinal:
        err = np.abs(y_pred - y_true)
        m["mae"] = float(err.mean())
        m["off_by_one"] = float((err <= 1).mean())
        try:
            k = cohen_kappa_score(y_true.astype(int), y_pred.astype(int),
                                  labels=labels, weights="quadratic")
            # cohen_kappa_score returns NaN (without raising) when both vectors
            # are a single identical constant; never let that reach argmax.
            m["qwk"] = float(k) if np.isfinite(k) else 0.0
        except ValueError:
            m["qwk"] = 0.0
    else:
        m["f1_positive"] = f1_score(y_true, y_pred, zero_division=0)
    return m


def confusion(y_true, y_pred, labels) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true {l}" for l in labels],
                        columns=[f"pred {l}" for l in labels])


# ---------------------------------------------------------------------
# The critical-SL metric
# ---------------------------------------------------------------------
def critical_sl_from_labels(sl: np.ndarray, regime_idx: np.ndarray,
                            threshold: int = 5) -> float:
    """Lowest SL at which regime >= threshold. NaN if the block never reaches it."""
    sl = np.asarray(sl, dtype=float)
    hit = np.asarray(regime_idx, dtype=float) >= threshold
    return float(sl[hit].min()) if hit.any() else float("nan")


def critical_sl_table(df_block: pd.DataFrame, pred_idx, threshold: int = 5
                      ) -> pd.DataFrame:
    """Per-block experimental vs predicted critical SL.

    `df_block` must carry columns fuel, diluent, phi, SL, Le, is_CO2, y_A.
    Censored blocks (model never predicts >= V) are recorded as NaN and also
    reported with a censored surrogate of max(SL) + one 2.5 cm/s step, so a
    model that simply refuses to fire is not rewarded with a missing row.
    """
    d = df_block.copy()
    d["pred_idx"] = np.asarray(pred_idx)
    rows = []
    for (fuel, dil, phi), g in d.groupby(["fuel", "diluent", "phi"], sort=True):
        g = g.sort_values("SL")
        exp = critical_sl_from_labels(g.SL, g.y_A, threshold)
        prd = critical_sl_from_labels(g.SL, g.pred_idx, threshold)
        prd_cens = prd if np.isfinite(prd) else float(g.SL.max()) + SL_STEP
        rows.append({
            "fuel": fuel, "diluent": dil, "phi": phi, "Le": round(g.Le.mean(), 3),
            "n": len(g), "critical_SL_exp": exp, "critical_SL_pred": prd,
            "critical_SL_pred_censored": prd_cens,
            "abs_error": abs(prd - exp) if np.isfinite(prd) and np.isfinite(exp) else np.nan,
            "abs_error_censored": abs(prd_cens - exp) if np.isfinite(exp) else np.nan,
            "censored": not np.isfinite(prd),
        })
    return pd.DataFrame(rows)


def critical_sl_summary(tab: pd.DataFrame) -> dict:
    """Summarise the per-block critical-SL table.

    Always quote `n_blocks_censored` next to `crit_SL_MAE`. The censored
    surrogate max(SL)+one step is a CONSERVATIVE penalty, not a neutral one: on
    the C2H4/N2 phi=0.8 block the experimental critical SL is the top of the
    sweep, so a model that never predicts regime >= V anywhere is charged only
    2.5 cm/s -- indistinguishable from a one-step miss. Firing too early, by
    contrast, is penalised without bound within the block. A model that refuses
    to fire is therefore under-punished, and the MAE alone hides it.

    `crit_SL_MAE_fired_blocks_only` averages over a MODEL-DEPENDENT subset of
    blocks (the ones where the model fired at all), so it is NOT comparable
    across models; the accompanying block count says how many it covers.
    """
    fired = tab.abs_error.notna()
    valid = tab.abs_error_censored.notna()
    return {
        "crit_SL_MAE": float(tab.abs_error_censored.mean()),
        "crit_SL_MAE_fired_blocks_only": float(tab.abs_error.mean()),
        "n_blocks_fired": int(fired.sum()),
        "crit_SL_max_err": float(tab.abs_error_censored.max()),
        # Restrict to blocks that HAVE an experimental critical SL, so a NaN is
        # never silently counted as a failure in the denominator.
        "crit_SL_within_1step": float(
            (tab.abs_error_censored[valid] <= SL_STEP).mean()) if valid.any()
            else float("nan"),
        "n_blocks_censored": int(tab.censored.sum()),
    }
