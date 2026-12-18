"""Feature engineering.

Two ideas carry over from the competition work and are enforced here:

1. The target is modelled in ``log1p`` space (medical costs are heavily
   right-skewed) and every metric is converted back to the original scale.
2. Leakage discipline: columns listed as leakage columns (observed cost
   components of the target) are dropped from the feature matrix explicitly,
   and the drop is returned so callers can log/audit it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DatasetConfig


def split_features_target(
    df: pd.DataFrame, cfg: DatasetConfig
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Return (one-hot feature matrix, log1p target, dropped leakage columns)."""
    if cfg.target_column not in df.columns:
        raise ValueError(f"target column {cfg.target_column!r} not in dataset")

    dropped = [c for c in cfg.leakage_columns if c in df.columns]
    drop = {cfg.target_column, *cfg.id_columns, *dropped}
    feature_df = df.drop(columns=[c for c in df.columns if c in drop])

    cats = [c for c in cfg.categorical_columns if c in feature_df.columns]
    X = pd.get_dummies(feature_df, columns=cats, drop_first=False, dummy_na=True)
    y_log = np.log1p(df[cfg.target_column].to_numpy(dtype=float))
    return X, y_log, dropped


def align_features(train_X: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Reindex another frame (e.g. test) onto the training feature columns."""
    return other.reindex(columns=train_X.columns, fill_value=0)
