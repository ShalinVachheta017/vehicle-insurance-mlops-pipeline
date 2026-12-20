"""Rank customers by probability of interest, highest first.

python scripts/score_customers.py customers.csv model.pkl > ranked.csv
python scripts/score_customers.py customers.csv model.pkl --calls 100000 --min-share 0.05 > calls.csv

--calls keeps only that many customers. --min-share first gives every age group its best
customers (here the top 5% of each group); the remaining calls go to the highest
probabilities. Without it, customers under 26 or over 65 are almost never called.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import encode_features
from src.utils.main_utils import load_object

AGE_EDGES = [0, 25, 35, 50, 65, 200]


def choose_calls(probability, age, calls: int, min_share: float = 0.0) -> np.ndarray:
    """True for each customer to call."""
    probability = np.asarray(probability)
    group = pd.cut(np.asarray(age), AGE_EDGES, labels=False)
    chosen = np.zeros(len(probability), bool)
    best_first = np.argsort(-probability, kind="stable")
    for g in np.unique(group):
        members = best_first[group[best_first] == g]
        chosen[members[: int(min_share * len(members))]] = True
    if chosen.sum() > calls:
        raise ValueError(f"The minimum share needs {chosen.sum()} calls, but only {calls} are planned.")
    rest = best_first[~chosen[best_first]]
    chosen[rest[: calls - chosen.sum()]] = True
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("customers_csv")
    parser.add_argument("model_path")
    parser.add_argument("--calls", type=int)
    parser.add_argument("--min-share", type=float, default=0.0)
    args = parser.parse_args()
    if args.min_share and args.calls is None:
        parser.error("--min-share needs --calls")
    customers = pd.read_csv(args.customers_csv)
    # Loading a pickle runs code: only load a model file you produced yourself.
    model = load_object(args.model_path)
    customers["probability"] = model.predict_proba(encode_features(customers))
    if args.calls is not None:
        customers = customers[choose_calls(customers.probability, customers.Age, args.calls, args.min_share)]
    customers.sort_values("probability", ascending=False).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
