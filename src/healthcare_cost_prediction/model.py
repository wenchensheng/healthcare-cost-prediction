"""Model training and cross-validation.

The model is scikit-learn's HistGradientBoostingRegressor trained on the
log1p target. Cross-validation reports RMSE / MAE / R^2 on the *original*
cost scale, matching how the Kaggle competitions scored submissions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from .config import CVConfig, ModelConfig


def make_model(cfg: ModelConfig) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=cfg.max_iter,
        learning_rate=cfg.learning_rate,
        max_leaf_nodes=cfg.max_leaf_nodes,
        random_state=cfg.random_state,
    )


def cross_validate(
    X: pd.DataFrame, y_log: np.ndarray, model_cfg: ModelConfig, cv_cfg: CVConfig
) -> dict:
    """Run K-fold CV; return fold and aggregate metrics on the original scale."""
    kf = KFold(n_splits=cv_cfg.n_splits, shuffle=cv_cfg.shuffle,
               random_state=cv_cfg.random_state)
    oof_log = np.zeros(len(X))
    fold_rmses: list[float] = []
    for tr, te in kf.split(X):
        model = make_model(model_cfg)
        model.fit(X.iloc[tr], y_log[tr])
        oof_log[te] = model.predict(X.iloc[te])
        fold_rmses.append(
            float(np.sqrt(mean_squared_error(np.expm1(y_log[te]), np.expm1(oof_log[te]))))
        )

    pred = np.expm1(oof_log)
    true = np.expm1(y_log)
    return {
        "fold_rmse_original_scale": fold_rmses,
        "cv_rmse_original_scale": float(np.sqrt(mean_squared_error(true, pred))),
        "cv_mae_original_scale": float(mean_absolute_error(true, pred)),
        "cv_r2_original_scale": float(r2_score(true, pred)),
        "oof_predictions_original_scale": pred,
    }


def train_full(X: pd.DataFrame, y_log: np.ndarray, model_cfg: ModelConfig):
    """Train one model on all rows (for scoring a hold-out/test set)."""
    model = make_model(model_cfg)
    model.fit(X, y_log)
    return model


def predict_original_scale(model, X: pd.DataFrame) -> np.ndarray:
    """Predict and convert back to the original cost scale, clipped at 0."""
    return np.clip(np.expm1(model.predict(X)), 0, None)
