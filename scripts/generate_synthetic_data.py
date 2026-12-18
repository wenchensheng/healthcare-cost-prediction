"""Generate the small synthetic example dataset in examples/.

The output is 100% synthetic (formula + noise, fixed seed). It only mimics
the schema of the public Medical Cost Personal dataset so the pipeline and
its tests can run without redistributing any real data.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from healthcare_cost_prediction.data import make_synthetic_insurance


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="examples/sample_insurance.csv")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    df = make_synthetic_insurance(n=args.n, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} synthetic rows)")


if __name__ == "__main__":
    main()
