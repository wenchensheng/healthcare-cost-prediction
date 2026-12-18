"""Run the cross-validated baseline locally (no Kaggle paths required).

Usage:
    python scripts/run_baseline.py --data examples/sample_insurance.csv
    python scripts/run_baseline.py --data path/to/insurance.csv --config config.yaml \
        --out metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from healthcare_cost_prediction.config import Config
from healthcare_cost_prediction.data import load_csv
from healthcare_cost_prediction.features import split_features_target
from healthcare_cost_prediction.model import cross_validate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="CSV with a target column")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="metrics.json")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    df = load_csv(args.data)
    X, y_log, dropped = split_features_target(df, cfg.dataset)
    if dropped:
        print(f"leakage guard: dropped columns {dropped}")
    print(f"rows: {len(df)} | features: {X.shape[1]}")

    t0 = time.time()
    results = cross_validate(X, y_log, cfg.model, cfg.cv)
    wall = time.time() - t0
    for i, r in enumerate(results["fold_rmse_original_scale"]):
        print(f"fold {i}: RMSE (original scale) = {r:.2f}")
    print(f"CV RMSE: {results['cv_rmse_original_scale']:.2f}")
    print(f"CV MAE:  {results['cv_mae_original_scale']:.2f}")
    print(f"CV R^2:  {results['cv_r2_original_scale']:.4f}")

    metrics = {
        "data": args.data,
        "rows": len(df),
        "model": "HistGradientBoostingRegressor (log1p target, one-hot cats)",
        "dropped_leakage_columns": dropped,
        **{k: v for k, v in results.items() if not k.startswith("oof_")},
        "wall_seconds": wall,
    }
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
