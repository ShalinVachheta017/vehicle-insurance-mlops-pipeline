"""Train and evaluate the vehicle-response model using a local CSV."""
import argparse
import sys
from pathlib import Path

import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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

    x_train = prepare_features(
        x_train_df.assign(**{TARGET_COLUMN: y_train})
    )
    x_test = prepare_features(
        x_test_df.assign(**{TARGET_COLUMN: y_test})
    ).reindex(columns=x_train.columns, fill_value=0)

    preprocessor = ColumnTransformer(
        transformers=[
            ("StandardScaler", StandardScaler(), ["Age", "Vintage"]),
            ("MinMaxScaler", MinMaxScaler(), ["Annual_Premium"]),
        ],
        remainder="passthrough",
    )
    x_train = preprocessor.fit_transform(x_train)
    x_test = preprocessor.transform(x_test)

    sampler = SMOTEENN(sampling_strategy="minority", random_state=RANDOM_STATE)
    x_train_resampled, y_train_resampled = sampler.fit_resample(x_train, y_train)

    config = ModelTrainerConfig()
    model = RandomForestClassifier(
        n_estimators=config._n_estimators,
        min_samples_split=config._min_samples_split,
        min_samples_leaf=config._min_samples_leaf,
        max_depth=config._max_depth,
        criterion=config._criterion,
        random_state=config._random_state,
    )
    model.fit(x_train_resampled, y_train_resampled)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    test_accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    normalized_matrix = matrix / matrix.sum(axis=1, keepdims=True)

    print(f"Dataset: {data_path}")
    print(f"Train rows before resampling: {len(y_train):,}")
    print(f"Train class counts after SMOTEENN: {pd.Series(y_train_resampled).value_counts().sort_index().to_dict()}")
    print(f"Untouched test rows: {len(y_test):,}")
    print(f"Test class counts: {y_test.value_counts().sort_index().to_dict()}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    test_f1 = f1_score(y_test, predictions)
    print(
        f"Expected F1 threshold ({config.expected_f1_score:.2f}) met: "
        f"{test_f1 >= config.expected_f1_score}"
    )
    print("\nConfusion matrix (rows=true [0, 1], columns=predicted [0, 1]):")
    print(matrix)
    print("\nConfusion matrix normalized by true class:")
    print(normalized_matrix)
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["No response", "Response"],
            zero_division=0,
            digits=4,
        )
    )
    print(f"Average precision: {average_precision_score(y_test, probabilities):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, probabilities):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path, help="Path to the original, unresampled CSV.")
    args = parser.parse_args()
    evaluate(args.data_path)
