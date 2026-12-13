"""Compare a new batch of customers with the training data.

python scripts/drift_report.py notebook/data.csv new_customers.csv

PSI (population stability index) per column. Usual reading: under 0.1 stable,
0.1 to 0.25 watch, above 0.25 investigate. An alert starts a review, never an
automatic release.
"""
import sys

import numpy as np
import pandas as pd

NUMERIC = ["Age", "Annual_Premium", "Vintage"]
CATEGORIES = ["Region_Code", "Policy_Sales_Channel", "Vehicle_Age", "Vehicle_Damage", "Previously_Insured"]


def psi(reference: pd.Series, current: pd.Series, numeric: bool) -> float:
    if numeric:  # ten equal-sized bins of the reference data
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
        reference = pd.Series(np.searchsorted(edges, reference))
        current = pd.Series(np.searchsorted(edges, current))
    expected = reference.value_counts(normalize=True)
    actual = current.value_counts(normalize=True)
    expected, actual = expected.align(actual, fill_value=0)
    # A floor keeps the logarithm finite for categories missing on one side.
    expected, actual = expected.clip(lower=1e-4), actual.clip(lower=1e-4)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = [(name, psi(reference[name], current[name], name in NUMERIC)) for name in NUMERIC + CATEGORIES]
    table = pd.DataFrame(rows, columns=["column", "psi"])
    table["status"] = pd.cut(table.psi, [-1, 0.1, 0.25, np.inf], labels=["stable", "watch", "investigate"])
    return table


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(report(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])).round(4).to_string(index=False))
