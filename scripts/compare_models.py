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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from scripts.evaluate_local import prepare_features
from src.constants import MODEL_TRAINER_PARAMS, RANDOM_STATE

MODELS = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random forest": RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=50, n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient boosting, default": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "Gradient boosting, regularized": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, **MODEL_TRAINER_PARAMS),
}


def main() -> None:
    data = pd.read_csv(ROOT_DIR / "notebook" / "data.csv")
    train, _ = train_test_split(data, test_size=0.25, random_state=RANDOM_STATE, stratify=data.Response)
    x = prepare_features(train).astype(float)
    y = train.Response.to_numpy()
    folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    for name, model in MODELS.items():
        rows = []
        for fit_rows, score_rows in folds.split(x, y):
            model.fit(x.iloc[fit_rows], y[fit_rows])
            scores = model.predict_proba(x.iloc[score_rows])[:, 1]
            truth = y[score_rows]
            precision, recall, _ = precision_recall_curve(truth, scores)
            # Upper bound: the best threshold is picked on the scored fold itself.
            best_f1 = (2 * precision * recall / np.maximum(precision + recall, 1e-12)).max()
            top = np.argsort(-scores)[: len(scores) // 10]
            rows.append([average_precision_score(truth, scores), roc_auc_score(truth, scores),
                         best_f1, truth[top].mean()])
        ap, auc, f1, top10 = np.mean(rows, axis=0)
        print(f"{name:32s} AP {ap:.4f}  ROC AUC {auc:.4f}  best F1 {f1:.4f}  top-10% precision {top10:.4f}")


if __name__ == "__main__":
    main()
