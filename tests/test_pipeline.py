import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from healthcare_cost_prediction.config import Config, DatasetConfig
from healthcare_cost_prediction.data import (
    REQUIRED_PUBLIC_COLUMNS,
    load_csv,
    make_synthetic_insurance,
    validate_columns,
)
from healthcare_cost_prediction.features import (
    align_features,
    split_features_target,
)
from healthcare_cost_prediction.model import (
    cross_validate,
    predict_original_scale,
    train_full,
)


@pytest.fixture()
def synth() -> pd.DataFrame:
    return make_synthetic_insurance(n=200, seed=7)


def test_synthetic_schema_and_ranges(synth):
    assert list(synth.columns) == REQUIRED_PUBLIC_COLUMNS
    assert synth["charges"].gt(0).all()
    assert synth["age"].between(18, 64).all()
    assert set(synth["smoker"]) == {"yes", "no"}


def test_synthetic_is_deterministic():
    a = make_synthetic_insurance(n=50, seed=3)
    b = make_synthetic_insurance(n=50, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_smoker_effect_present(synth):
    # The generator gives smokers a 3.6x multiplier; the group means must show it.
    means = synth.groupby("smoker")["charges"].mean()
    assert means["yes"] > 2.0 * means["no"]


def test_validate_columns_raises_on_missing():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_columns(pd.DataFrame({"age": [30]}), REQUIRED_PUBLIC_COLUMNS)


def test_load_csv_roundtrip(tmp_path, synth):
    p = tmp_path / "d.csv"
    synth.to_csv(p, index=False)
    loaded = load_csv(p)
    assert len(loaded) == len(synth)


def test_features_one_hot_and_target_transform(synth):
    X, y_log, dropped = split_features_target(synth, DatasetConfig())
    assert dropped == []
    assert "charges" not in X.columns
    assert {"sex_female", "sex_male", "smoker_yes", "region_northeast"} <= set(X.columns)
    np.testing.assert_allclose(np.expm1(y_log), synth["charges"].to_numpy(dtype=float))


def test_features_drop_leakage_columns(synth):
    df = synth.assign(inpatient_cost=synth["charges"] * 0.4,
                       outpatient_cost=synth["charges"] * 0.6)
    cfg = DatasetConfig(leakage_columns=["inpatient_cost", "outpatient_cost"])
    X, _, dropped = split_features_target(df, cfg)
    assert dropped == ["inpatient_cost", "outpatient_cost"]
    assert "inpatient_cost" not in X.columns and "outpatient_cost" not in X.columns


def test_features_missing_target_raises(synth):
    with pytest.raises(ValueError, match="target column"):
        split_features_target(synth.drop(columns=["charges"]), DatasetConfig())


def test_align_features_fills_new_categories(synth):
    X, _, _ = split_features_target(synth, DatasetConfig())
    other = pd.get_dummies(synth.drop(columns=["charges"]).assign(region="midwest"))
    aligned = align_features(X, other)
    assert list(aligned.columns) == list(X.columns)
    assert aligned["region_northeast"].eq(0).all()


def test_config_defaults_and_yaml_override(tmp_path):
    cfg = Config()
    assert cfg.cv.n_splits == 5 and cfg.dataset.target_column == "charges"
    p = tmp_path / "c.yaml"
    p.write_text("cv:\n  n_splits: 3\nmodel:\n  max_iter: 10\n")
    cfg2 = Config.from_yaml(p)
    assert cfg2.cv.n_splits == 3 and cfg2.model.max_iter == 10
    assert cfg2.dataset.target_column == "charges"  # untouched keys keep defaults


def test_cross_validate_recovers_signal(synth):
    cfg = Config()
    cfg.model.max_iter = 60
    X, y_log, _ = split_features_target(synth, cfg.dataset)
    results = cross_validate(X, y_log, cfg.model, cfg.cv)
    assert len(results["fold_rmse_original_scale"]) == 5
    # Synthetic charges are formula-driven, so a GBM must beat a naive mean by far.
    naive_rmse = float(np.sqrt(np.mean((np.expm1(y_log) - np.expm1(y_log).mean()) ** 2)))
    assert results["cv_rmse_original_scale"] < 0.6 * naive_rmse
    assert results["cv_r2_original_scale"] > 0.5


def test_train_full_and_predict_nonnegative(synth):
    cfg = Config()
    X, y_log, _ = split_features_target(synth, cfg.dataset)
    model = train_full(X, y_log, cfg.model)
    preds = predict_original_scale(model, X)
    assert preds.shape == (len(synth),)
    assert (preds >= 0).all()
