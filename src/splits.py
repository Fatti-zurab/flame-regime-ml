"""
Split protocol.

1. Outer split  -- cross-FUEL holdout: train on CH4 + C3H8, test on C2H4.
   The test set is touched exactly once, at the very end.
2. Inner split  -- LeaveOneGroupOut over the 8 TRAINING blocks
   (group = fuel x diluent x phi). Plain random K-fold is FORBIDDEN here:
   consecutive rows inside a block differ by one 2.5 cm/s step in SL and are
   near-duplicates, so random folds put near-identical rows on both sides and
   inflate the score badly.

Everything returns index arrays / label arrays only -- no dataframes -- so the
caller keeps full control of the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from config import TEST_FUEL


def fuel_holdout(df: pd.DataFrame):
    """Return (train_idx, test_idx) positional arrays for the cross-fuel split."""
    is_test = (df.fuel == TEST_FUEL).to_numpy()
    idx = np.arange(len(df))
    return idx[~is_test], idx[is_test]


def block_groups(df: pd.DataFrame) -> np.ndarray:
    """Group label per row: fuel x diluent x phi (the 12 experimental series)."""
    return (df.fuel + "|" + df.diluent + "|" + df.phi.astype(str)).to_numpy()


def logo_splits(df_train: pd.DataFrame):
    """Yield (fit_idx, val_idx) for LeaveOneGroupOut over the 8 training blocks."""
    groups = block_groups(df_train)
    yield from LeaveOneGroupOut().split(np.zeros(len(df_train)), groups=groups)


def logo_cv(df_train: pd.DataFrame):
    """(cv_object, groups) pair for use with sklearn's *SearchCV."""
    return LeaveOneGroupOut(), block_groups(df_train)


def describe_split(df: pd.DataFrame) -> pd.DataFrame:
    tr, te = fuel_holdout(df)
    return pd.DataFrame({
        "n_rows": [len(tr), len(te)],
        "fuels": [sorted(df.fuel.iloc[tr].unique()), sorted(df.fuel.iloc[te].unique())],
        "n_blocks": [df.iloc[tr].groupby(["fuel", "diluent", "phi"]).ngroups,
                     df.iloc[te].groupby(["fuel", "diluent", "phi"]).ngroups],
    }, index=["TRAIN", "TEST"])
