"""Reproduce why the earlier scores looked far better than the model really was.

Needs one extra package: pip install imbalanced-learn
"""
import sys
from pathlib import Path

import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.components.model_trainer import build_model
from src.constants import RANDOM_STATE
from src.features import build_preprocessor, encode_features


def scaler():
    return ColumnTransformer(
        [("s", StandardScaler(), ["Age", "Vintage"]), ("m", MinMaxScaler(), ["Annual_Premium"])],
        remainder="passthrough")


def old_forest():
    return RandomForestClassifier(
        n_estimators=300, min_samples_split=7, min_samples_leaf=6, max_depth=10,
        criterion="entropy", random_state=101, n_jobs=-1)


def resample(x, y):
    return SMOTEENN(sampling_strategy="minority", random_state=RANDOM_STATE).fit_resample(x, y)


def show(name, model, x, y):
    predicted = model.predict(x)
    print(f"{name:50s} interested {y.mean():6.1%}  F1 {f1_score(y, predicted):.3f}  "
          f"precision {precision_score(y, predicted):.3f}  recall {recall_score(y, predicted):.3f}")


def main() -> None:
    data = pd.read_csv(ROOT_DIR / "notebook" / "data.csv")
    x, y = encode_features(data), data.Response.to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
    scale = scaler()
    train, test = scale.fit_transform(x_train), scale.transform(x_test)
    resampled_test = resample(test, y_test)

    old = old_forest().fit(*resample(train, y_train))
    keep = build_preprocessor()
    new_train, new_test = keep.fit_transform(x_train), keep.transform(x_test)
    new = build_model().fit(new_train, y_train)
    show("Old model, resampled test (the old claim)", old, *resampled_test)
    show("Old model, real test", old, test, y_test)
    show("Current model, real test", new, new_test, y_test)
    show("Current model, resampled test (misleading)", new, *resample(new_test, y_test))

    all_x, all_y = resample(scaler().fit_transform(x), y)
    a, b, c, d = train_test_split(all_x, all_y, test_size=0.25, random_state=RANDOM_STATE, stratify=all_y)
    show("Resample everything, then split (also wrong)", old_forest().fit(a, c), b, d)


if __name__ == "__main__":
    main()
