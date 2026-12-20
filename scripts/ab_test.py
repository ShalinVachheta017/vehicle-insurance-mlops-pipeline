"""Plan, assign and read the A/B test: model list (A) against the simple rule (B).

python scripts/ab_test.py size 0.05 0.20              buying rate in B, smallest gain worth finding
python scripts/ab_test.py assign customers.csv model.pkl 8158 > groups.csv
python scripts/ab_test.py read results.csv            needs the columns group, treated and bought (0/1)
"""
import sys
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import encode_features
from src.utils.main_utils import load_object

HOLDOUT = 0.10  # share of the chosen customers who are not called


def sample_size(base: float, gain: float, significance: float = 0.05, power: float = 0.80) -> int:
    """Chosen customers per group for a two-sided test. `gain` is relative: 0.20 is +20%."""
    new, z = base * (1 + gain), NormalDist().inv_cdf
    middle = (base + new) / 2
    top = z(1 - significance / 2) * sqrt(2 * middle * (1 - middle)) + z(power) * sqrt(base * (1 - base) + new * (1 - new))
    return ceil(top**2 / (new - base) ** 2)


def assign(customers: pd.DataFrame, probability, size: int, seed: int = 42) -> pd.DataFrame:
    """Split everyone at random first, then choose `size` customers inside each group."""
    rng = np.random.default_rng(seed)
    table = customers.assign(probability=probability, group=rng.permutation(np.arange(len(customers)) % 2))
    table["group"] = table.group.map({0: "A", 1: "B"})
    a = table[table.group == "A"].nlargest(size, "probability")
    fits_rule = (table.group == "B") & (table.Previously_Insured == 0) & (table.Vehicle_Damage == "Yes")
    if min(len(a), fits_rule.sum()) < size:
        raise ValueError(f"Not enough customers for {size} in each group.")
    b = table[fits_rule].sample(size, random_state=seed)
    chosen = pd.concat([a, b])
    chosen["treated"] = (rng.random(len(chosen)) >= HOLDOUT).astype(int)
    return chosen


def compare(first: pd.Series, second: pd.Series) -> dict:
    """Difference in buying rate with its 95% range and two-sided p-value."""
    p1, p2, n1, n2 = first.mean(), second.mean(), len(first), len(second)
    error = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pooled = (first.sum() + second.sum()) / (n1 + n2)
    pooled_error = sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / pooled_error if pooled_error else 0.0
    return {"rates": (p1, p2), "difference": p1 - p2, "low": p1 - p2 - 1.96 * error,
            "high": p1 - p2 + 1.96 * error, "p_value": 2 * (1 - NormalDist().cdf(abs(z)))}


def read(results: pd.DataFrame) -> dict:
    a, b = results[results.group == "A"], results[results.group == "B"]
    # Equal groups were planned. A very unlikely split means that something broke.
    z = (len(a) - len(b)) / sqrt(len(a) + len(b))
    split_p = 2 * (1 - NormalDist().cdf(abs(z)))
    called = results[results.treated == 1]
    return {"split_ok": split_p > 0.001,
            "A against B": compare(a.bought, b.bought),
            "called against not called (A)": compare(a[a.treated == 1].bought, a[a.treated == 0].bought),
            "bought per 100 calls": called.groupby("group").bought.mean().mul(100).round(2).to_dict()}


if __name__ == "__main__":
    command, *rest = sys.argv[1:] or [""]
    if command == "size" and len(rest) == 2:
        print(sample_size(float(rest[0]), float(rest[1])), "chosen customers in each group")
    elif command == "assign" and len(rest) == 3:
        people = pd.read_csv(rest[0])
        # Loading a pickle runs code: only load a model file you produced yourself.
        assign(people, load_object(rest[1]).predict_proba(encode_features(people)), int(rest[2])).to_csv(sys.stdout, index=False)
    elif command == "read" and len(rest) == 1:
        for name, value in read(pd.read_csv(rest[0])).items():
            print(name, value)
    else:
        sys.exit(__doc__)
