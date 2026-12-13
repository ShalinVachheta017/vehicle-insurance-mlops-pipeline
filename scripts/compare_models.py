"""5-fold cross-validation of candidate models on the training split only.

The 25% test split is never read, so choosing a model here does not bias the
score reported by evaluate_local.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.constants import MODEL_TRAINER_PARAMS, RANDOM_STATE
from src.features import MODEL_FEATURES, encode_features

MODELS = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random forest": RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=50, n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient boosting, default": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "Gradient boosting, regularized": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, **MODEL_TRAINER_PARAMS),
    "Regularized, class weights": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, class_weight="balanced", **MODEL_TRAINER_PARAMS),
}


def main() -> None:
    data = pd.read_csv(ROOT_DIR / "notebook" / "data.csv")
    train, _ = train_test_split(data, test_size=0.25, random_state=RANDOM_STATE, stratify=data.Response)
    x = encode_features(train).astype(float)
    y = train.Response.to_numpy()
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    runs = [(name, model, x) for name, model in MODELS.items()]
    runs.append(("Regularized, 8 features (current)", MODELS["Gradient boosting, regularized"], x[MODEL_FEATURES]))

    print("Mean +/- standard deviation over 5 folds")
    for name, model, data_in in runs:
        rows = []
        for fit_rows, score_rows in folds.split(data_in, y):
            model.fit(data_in.iloc[fit_rows], y[fit_rows])
            scores = model.predict_proba(data_in.iloc[score_rows])[:, 1]
            truth = y[score_rows]
            precision, recall, _ = precision_recall_curve(truth, scores)
            # Upper bound: the best threshold is picked on the scored fold itself.
            best_f1 = (2 * precision * recall / np.maximum(precision + recall, 1e-12)).max()
            top = np.argsort(-scores)[: len(scores) // 10]
            rows.append([average_precision_score(truth, scores), roc_auc_score(truth, scores),
                         best_f1, truth[top].mean(), brier_score_loss(truth, scores)])
        mean, spread = np.mean(rows, axis=0), np.std(rows, axis=0)
        labels = ("AP", "AUC", "best F1", "top-10%", "Brier")
        print(f"{name:34s}" + "  ".join(f"{n} {m:.4f}+/-{s:.4f}" for n, m, s in zip(labels, mean, spread)))


if __name__ == "__main__":
    main()
