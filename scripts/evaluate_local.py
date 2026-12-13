"""Train and evaluate the vehicle-response model using a local CSV."""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.components.model_trainer import build_model
from src.constants import RANDOM_STATE, TARGET_COLUMN
from src.entity.config_entity import ModelTrainerConfig


def prepare_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    features = dataframe.drop(
        columns=[TARGET_COLUMN, "id", "_id"], errors="ignore"
    ).copy()
    if "Gender" in features.columns:
        features["Gender"] = features["Gender"].map({"Female": 0, "Male": 1}).astype(int)
    features = pd.get_dummies(features, drop_first=True)
    return features.rename(
        columns={
            "Vehicle_Age_< 1 Year": "Vehicle_Age_lt_1_Year",
            "Vehicle_Age_> 2 Years": "Vehicle_Age_gt_2_Years",
        }
    )


def top_share(y_true, scores, share=0.10):
    """Response rate among the highest-scored share of customers."""
    return y_true.iloc[(-scores).argsort()[: int(len(scores) * share)]].mean()


def evaluate(data_path: Path) -> None:
    dataframe = pd.read_csv(data_path)
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Dataset is missing target column {TARGET_COLUMN!r}.")

    x_train_df, x_test_df, y_train, y_test = train_test_split(
        dataframe.drop(columns=[TARGET_COLUMN]),
        dataframe[TARGET_COLUMN],
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=dataframe[TARGET_COLUMN],
    )

    x_train = prepare_features(x_train_df)
    x_test = prepare_features(x_test_df).reindex(columns=x_train.columns, fill_value=0)

    preprocessor = ColumnTransformer(
        transformers=[
            ("StandardScaler", StandardScaler(), ["Age", "Vintage"]),
            ("MinMaxScaler", MinMaxScaler(), ["Annual_Premium"]),
        ],
        remainder="passthrough",
    )
    x_train = preprocessor.fit_transform(x_train)
    x_test = preprocessor.transform(x_test)

    model = build_model().fit(x_train, y_train)
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    baseline_probabilities = baseline.predict_proba(x_test)[:, 1]
    config = ModelTrainerConfig()
    test_f1 = f1_score(y_test, predictions)
    base_rate = y_test.mean()

    print(f"Dataset: {data_path}")
    print(f"Train rows: {len(y_train):,}   Untouched test rows: {len(y_test):,}")
    print(f"Test class counts: {y_test.value_counts().sort_index().to_dict()}")
    print(f"Decision threshold (tuned on training rows): {model.best_threshold_:.3f}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Expected F1 threshold ({config.expected_f1_score:.2f}) met: {test_f1 >= config.expected_f1_score}")
    print("\nConfusion matrix (rows=true [0, 1], columns=predicted [0, 1]):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=[0, 1],
                                target_names=["No response", "Response"], zero_division=0, digits=4))
    for name, scores in (("Model", probabilities), ("Logistic regression baseline", baseline_probabilities)):
        top = top_share(y_test, scores)
        print(
            f"{name}: average precision {average_precision_score(y_test, scores):.4f}, "
            f"ROC AUC {roc_auc_score(y_test, scores):.4f}, "
            f"top-10% precision {top:.4f}, lift {top / base_rate:.2f}"
        )
    print(f"Random outreach precision: {base_rate:.4f}")

    # Are the probabilities usable as probabilities? Lower Brier is better.
    print(f"Brier score: {brier_score_loss(y_test, probabilities):.4f} "
          f"(always predicting the base rate: {base_rate * (1 - base_rate):.4f})")

    groups = pd.DataFrame({
        "Gender": x_test_df["Gender"].to_numpy(),
        "Age band": pd.cut(x_test_df["Age"], [0, 25, 35, 50, 65, 200],
                           labels=["<=25", "26-35", "36-50", "51-65", ">65"]).to_numpy(),
        "interested": y_test.to_numpy(),
        "contacted": predictions,
    })
    for column in ("Gender", "Age band"):
        print(f"\nBy {column}:")
        print(pd.DataFrame({
            name: {
                "customers": len(rows),
                "interest rate": rows.interested.mean(),
                "contacted": rows.contacted.mean(),
                "interested found": rows.contacted[rows.interested == 1].mean(),
            }
            for name, rows in groups.groupby(column, observed=True)
        }).T.round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path, help="Path to the original CSV.")
    args = parser.parse_args()
    evaluate(args.data_path)
