"""Check a new batch of customers, with or without the true answers.

python scripts/monitor.py train.csv new_batch.csv model.pkl [previous_batch.csv]

Without answers (usual in production):
  1. data drift        do the customers look different? (PSI per column)
  2. prediction drift  does the model answer differently? (PSI and share of "yes")
  3. confidence        how sure is the model, and what precision does it expect?
With the previous batch (both need an id column):
  5. stability         did the same customer jump between yes and no since last time?

With a Response column in the new batch:
  4. real results      precision, recall and lift against what was expected

The expected precision is the mean probability of the customers the model says "yes" to.
It is right only while people behave as they did in training, so it cannot see concept
drift. Only check 4 can. One JSON line is added to artifact/monitoring.jsonl. The exit
code is 1 when something needs a look: a person decides what to do next.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from scripts.drift_report import psi, report
from src.features import encode_features
from src.utils.main_utils import load_object

MOVE = 0.05  # 5 percentage points


def score(model, customers: pd.DataFrame):
    x = encode_features(customers)
    return np.asarray(model.predict_proba(x)), np.asarray(model.predict(x)).astype(bool)


def summary(p, yes) -> dict:
    return {"yes_share": yes.mean(), "mean_probability": p.mean(),
            "confidence": np.maximum(p, 1 - p).mean(),
            "expected_precision": p[yes].mean() if yes.any() else None}


def flipped_share(previous: pd.DataFrame, batch: pd.DataFrame, model) -> float:
    """Share of customers in both batches whose yes/no changed. Customers change slowly, so
    many flips point to broken data or an unplanned model change."""
    old, new = previous.drop_duplicates("id").set_index("id"), batch.drop_duplicates("id").set_index("id")
    both = old.index.intersection(new.index)
    if both.empty:
        raise ValueError("The two batches have no customer in common.")
    return float((score(model, old.loc[both])[1] != score(model, new.loc[both])[1]).mean())


def check(reference: pd.DataFrame, batch: pd.DataFrame, model, previous: pd.DataFrame | None = None) -> dict:
    p0, yes0 = score(model, reference)
    p, yes = score(model, batch)
    before, now = summary(p0, yes0), summary(p, yes)
    columns = report(reference, batch)
    alerts = [f"data drift in {c}" for c in columns.column[columns.psi > 0.25]]
    prediction_psi = psi(pd.Series(p0), pd.Series(p), numeric=True)
    if prediction_psi > 0.25 or abs(now["yes_share"] - before["yes_share"]) > MOVE:
        alerts.append("prediction drift")
    if not yes.any() or before["expected_precision"] - now["expected_precision"] > MOVE:
        alerts.append("lower confidence in the customers to call")
    result = {"rows": len(batch), "data_psi": dict(zip(columns.column, columns.psi.round(4))),
              "prediction_psi": prediction_psi, **now}
    if previous is not None:
        result["flipped_share"] = flipped_share(previous, batch, model)
        if result["flipped_share"] > MOVE:
            alerts.append("unstable answers")
    if "Response" in batch and yes.any():
        y = batch.Response.to_numpy()
        real = {"precision": y[yes].mean(), "recall": yes[y == 1].mean() if y.any() else None,
                "lift": y[yes].mean() / y.mean() if y.any() else 0.0}
        result["real"] = real
        if now["expected_precision"] - real["precision"] > MOVE or real["lift"] < 2:
            alerts.append("real results below expectation")
    return {**result, "alerts": alerts}


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    # Loading a pickle runs code: only load a model file you produced yourself.
    found = check(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]), load_object(sys.argv[3]),
                  pd.read_csv(sys.argv[4]) if len(sys.argv) == 5 else None)
    found = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "batch": sys.argv[2], **found}
    print(json.dumps(found, indent=2, default=float))
    log = ROOT_DIR / "artifact" / "monitoring.jsonl"
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf8") as file:
        file.write(json.dumps(found, default=float) + "\n")
    sys.exit(1 if found["alerts"] else 0)
