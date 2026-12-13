"""Numbers and pictures for the model card, measured on the untouched test split.

pip install -r requirements-dev.txt
python scripts/model_report.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.components.model_trainer import build_model  # noqa: E402
from src.constants import RANDOM_STATE  # noqa: E402
from src.features import MODEL_FEATURES, build_preprocessor, encode_features  # noqa: E402
from src.utils.main_utils import read_yaml_file  # noqa: E402

FIGURES = ROOT_DIR / "docs" / "figures"


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=150)
    plt.close("all")


def main() -> None:
    data = pd.read_csv(ROOT_DIR / "notebook" / "data.csv")
    train, test = train_test_split(data, test_size=0.25, random_state=RANDOM_STATE, stratify=data.Response)
    preprocessor = build_preprocessor()
    x_train = preprocessor.fit_transform(encode_features(train))
    x_test = preprocessor.transform(encode_features(test))
    model = build_model().fit(x_train, train.Response)
    p = model.predict_proba(x_test)[:, 1]
    y = test.Response.to_numpy()
    order = np.argsort(-p)
    found = np.cumsum(y[order]) / y.sum()
    share = np.arange(1, len(y) + 1) / len(y)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("Call budget")
    for budget in (0.05, 0.10, 0.20, 0.28, 0.40, 0.50):
        k = int(budget * len(y))
        print(f"  call {budget:.0%}: reach {found[k - 1]:.1%} of interested, lift {y[order[:k]].mean() / y.mean():.2f}")
    plt.figure(figsize=(7, 4.5))
    plt.plot(share, found, label="model")
    plt.plot([0, 1], [0, 1], "--", label="random calls")
    plt.scatter([0.28], [found[int(0.28 * len(y)) - 1]])
    plt.xlabel("share of customers called")
    plt.ylabel("share of interested customers reached")
    plt.legend()
    save("call_budget.png")

    # Cost of a call. Probabilities are calibrated, so call while expected profit > 0.
    costs = read_yaml_file(str(ROOT_DIR / "config" / "business.yaml"))
    worth = costs["conversion_rate"] * costs["value_per_sale"]
    profit = np.cumsum(y[order] * worth - costs["cost_per_call"])
    break_even = costs["cost_per_call"] / worth
    called = int((p > break_even).sum())
    print(f"\nProfit with ASSUMED costs ({costs['currency']})")
    print(f"  break-even probability {break_even:.3f}: call {called / len(y):.1%}, profit {profit[called - 1]:,.0f}")
    print(f"  best point on this test set: call {share[profit.argmax()]:.1%}, profit {profit.max():,.0f}")
    print(f"  calling everyone: profit {profit[-1]:,.0f}")
    for rate in (0.05, 0.10, 0.20, 0.40):
        line = costs["cost_per_call"] / (rate * costs["value_per_sale"])
        print(f"  if conversion is {rate:.0%}: call {(p > line).mean():.1%} of customers")
    plt.figure(figsize=(7, 4.5))
    plt.plot(share, profit / 1000)
    plt.axvline(called / len(y), linestyle="--")
    plt.xlabel("share of customers called, best first")
    plt.ylabel(f"profit, thousand {costs['currency']} (assumed costs)")
    save("profit_curve.png")

    print("\nCalibration by tenth (predicted, observed)")
    tenth = pd.qcut(p, 10, labels=False, duplicates="drop")
    for i in range(tenth.max() + 1):
        print(f"  {p[tenth == i].mean():.3f}  {y[tenth == i].mean():.3f}")

    budget = np.zeros(len(y), bool)
    budget[order[: int(0.28 * len(y))]] = True
    groups = pd.DataFrame({
        "Age": pd.cut(test.Age, [0, 25, 35, 45, 55, 65, 200],
                      labels=["<=25", "26-35", "36-45", "46-55", "56-65", ">65"]).to_numpy(),
        "Gender": test.Gender.to_numpy(), "y": y, "called": budget,
    })
    for column in ("Age", "Gender"):
        print(f"\nBy {column}, calling the top 28%")
        for name, rows in groups.groupby(column, observed=True):
            print(f"  {name}: customers {len(rows)}, interest {rows.y.mean():.1%}, "
                  f"called {rows.called.mean():.1%}, interested reached {rows.called[rows.y == 1].mean():.1%}")

    # SHAP: what pushes a prediction up or down (in log-odds).
    sample = pd.DataFrame(x_test, columns=MODEL_FEATURES).sample(2000, random_state=RANDOM_STATE)
    explanation = shap.TreeExplainer(model.estimator_)(sample)
    shap.plots.beeswarm(explanation, show=False, max_display=len(MODEL_FEATURES))
    save("shap_summary.png")
    best = int(np.argmax(model.predict_proba(sample.to_numpy())[:, 1]))
    shap.plots.waterfall(explanation[best], show=False)
    save("shap_one_customer.png")


if __name__ == "__main__":
    main()
