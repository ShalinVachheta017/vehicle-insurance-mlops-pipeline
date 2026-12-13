"""Rank customers by probability of interest, highest first.

python scripts/score_customers.py customers.csv artifact/<run>/model_trainer/trained_model/model.pkl > ranked.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import encode_features
from src.utils.main_utils import load_object


def main(customers_csv: str, model_path: str) -> None:
    customers = pd.read_csv(customers_csv)
    # Loading a pickle runs code: only load a model file you produced yourself.
    model = load_object(model_path)
    customers["probability"] = model.predict_proba(encode_features(customers))
    customers.sort_values("probability", ascending=False).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
