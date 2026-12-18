"""Data loading, schema validation, and synthetic example data.

The synthetic generator exists so the pipeline and tests can run anywhere
without redistributing anyone's data. It mimics the *shape* of the public
Medical Cost Personal dataset (same columns, plausible ranges, a strong
smoker effect) but every row is generated from a formula plus noise — it
contains no real person's data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_PUBLIC_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"dataset at {path} is empty")
    return df


def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing required columns: {missing}")


def make_synthetic_insurance(n: int = 200, seed: int = 7) -> pd.DataFrame:
    """Generate a small, clearly synthetic insurance-like dataset.

    Charges follow a transparent formula (age, BMI and a large smoker
    multiplier) plus log-normal noise, so tests can assert the pipeline
    recovers a strong signal. Not real data; do not use for research.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 65, size=n)
    sex = rng.choice(["female", "male"], size=n)
    bmi = np.clip(rng.normal(30.0, 6.0, size=n), 15.0, 55.0)
    children = rng.integers(0, 5, size=n)
    smoker = rng.choice(["yes", "no"], size=n, p=[0.2, 0.8])
    region = rng.choice(["northeast", "northwest", "southeast", "southwest"], size=n)

    base = 1200.0 + 260.0 * age + 320.0 * np.maximum(bmi - 30.0, 0) + 480.0 * children
    charges = base * np.where(smoker == "yes", 3.6, 1.0)
    charges = charges * rng.lognormal(mean=0.0, sigma=0.25, size=n)

    return pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "bmi": np.round(bmi, 2),
            "children": children,
            "smoker": smoker,
            "region": region,
            "charges": np.round(charges, 2),
        }
    )
