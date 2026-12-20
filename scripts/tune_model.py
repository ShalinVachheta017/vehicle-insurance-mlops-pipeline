"""Hyperparameter tuning with one training part and one validation part (no folds).

python scripts/tune_model.py [number of random settings, default 40]

Fit 60% / validate 15% / test 25%. Every choice uses the validation part; the test
part is scored once, at the end. Results go to artifact/tuning.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.constants import MODEL_TRAINER_PARAMS, RANDOM_STATE
from src.features import MODEL_FEATURES, encode_features

CODES = [MODEL_FEATURES.index(c) for c in ("Region_Code", "Policy_Sales_Channel")]  # codes, not amounts
AGE_EDGES, AGE_NAMES = [0, 25, 35, 50, 65, 200], ["<=25", "26-35", "36-50", "51-65", ">65"]
CALL_SHARE = 0.28
BASE = {k: v for k, v in MODEL_TRAINER_PARAMS.items() if k in
        ("learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")}


def make(patience=40, max_iter=2000, **params):
    return HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=True, max_iter=max_iter,
                                          n_iter_no_change=patience, **params)


def bands(age):
    return pd.cut(age, AGE_EDGES, labels=False).to_numpy()


def describe(y, p, band):
    """Overall scores, ranking inside each age band, and who is reached with a fixed number of calls."""
    called = np.zeros(len(y), bool)
    called[np.argsort(-p, kind="stable")[: int(CALL_SHARE * len(y))]] = True
    return {"ap": average_precision_score(y, p), "auc": roc_auc_score(y, p), "loss": log_loss(y, p),
            "found": int(y[called].sum()),
            "band_auc": [roc_auc_score(y[band == b], p[band == b]) for b in range(5)],
            "band_reach": [called[(band == b) & (y == 1)].mean() for b in range(5)]}


def paired(y, new, old, rounds=300):
    """95% range of the gain in average precision, on the same resampled customers."""
    rng = np.random.default_rng(RANDOM_STATE)
    gains = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        gains.append(average_precision_score(y[i], new[i]) - average_precision_score(y[i], old[i]))
    return [float(v) for v in np.percentile(gains, [2.5, 97.5])]


def main(trials: int) -> None:
    data = pd.read_csv(ROOT_DIR / "notebook" / "data.csv")
    work, test = train_test_split(data, test_size=0.25, random_state=RANDOM_STATE, stratify=data.Response)
    fit, val = train_test_split(work, test_size=0.20, random_state=RANDOM_STATE, stratify=work.Response)
    x, xv, xw, xt = (encode_features(d)[MODEL_FEATURES].to_numpy(float) for d in (fit, val, work, test))
    y, yv, yw, yt = (d.Response.to_numpy() for d in (fit, val, work, test))
    band_fit, band_val, band_test = bands(fit.Age), bands(val.Age), bands(test.Age)
    out = {"rows": [len(y), len(yv), len(yt)], "age_bands": AGE_NAMES}

    # 1. Training curves: loss after every tree, for several learning rates.
    out["curves"] = {}
    for rate in (0.01, 0.03, 0.1, 0.3):
        model = make(patience=10**6, max_iter=1000, **{**BASE, "learning_rate": rate}).fit(x, y, X_val=xv, y_val=yv)
        train_loss, val_loss = -model.train_score_, -model.validation_score_
        out["curves"][rate] = {"train": train_loss[::10].tolist(), "val": val_loss[::10].tolist(),
                               "best_tree": int(val_loss.argmin()), "best_loss": float(val_loss.min())}
        print(f"learning rate {rate}: lowest validation loss {val_loss.min():.5f} after {val_loss.argmin()} trees", flush=True)

    # 2. Random search. Early stopping on the validation part picks the number of trees.
    rng = np.random.default_rng(RANDOM_STATE)
    settings = [dict(BASE), dict(BASE, categorical_features=CODES)]
    while len(settings) < trials:
        s = {"learning_rate": float(rng.choice([0.01, 0.02, 0.03, 0.05, 0.1])),
             "max_leaf_nodes": int(rng.choice([7, 15, 31, 63, 127])),
             "min_samples_leaf": int(rng.choice([20, 50, 100, 200, 500])),
             "l2_regularization": float(rng.choice([0, 1, 10, 50])),
             "max_features": float(rng.choice([0.3, 0.5, 0.75, 1.0]))}
        if rng.random() < 0.5:
            s["categorical_features"] = CODES
        settings.append(s)
    out["search"] = []
    for s in settings:
        model = make(**s).fit(x, y, X_val=xv, y_val=yv)
        p = model.predict_proba(xv)[:, 1]
        out["search"].append({**s, "categorical_features": "categorical_features" in s, "trees": model.n_iter_,
                              "ap": average_precision_score(yv, p), "auc": roc_auc_score(yv, p), "loss": log_loss(yv, p)})
    order = sorted(range(trials), key=lambda i: -out["search"][i]["ap"])
    best = settings[order[0]]
    print("\nValidation ranking\n", pd.DataFrame(out["search"]).sort_values("ap", ascending=False).head(12).round(5).to_string())
    print("current settings rank", order.index(0) + 1, "of", trials)

    # 3. Ideas for the age groups we miss, on the validation part.
    hard = np.isin(band_fit, [0, 3, 4])
    fitted = make(**best).fit(x, y, X_val=xv, y_val=yv)
    ideas = {"tuned": fitted.predict_proba(xv)[:, 1]}
    for weight in (3, 10):
        w = np.where(hard & (y == 1), weight, 1.0)
        ideas[f"interested people in missed ages count x{weight}"] = make(**best).fit(
            x, y, sample_weight=w, X_val=xv, y_val=yv).predict_proba(xv)[:, 1]
    separate = np.zeros(len(yv))
    for b in range(5):
        a, v = band_fit == b, band_val == b
        separate[v] = make(**best).fit(x[a], y[a], X_val=xv[v], y_val=yv[v]).predict_proba(xv[v])[:, 1]
    ideas["one model per age group"] = separate
    out["ages"] = {name: describe(yv, p, band_val) for name, p in ideas.items()}
    print("\nAge ideas (validation)")
    for name, r in out["ages"].items():
        print(f"{name:52s} AP {r['ap']:.4f} found {r['found']}  reach", np.round(r["band_reach"], 3), " AUC inside", np.round(r["band_auc"], 3))

    # 4. Test part, once: refit on fit + validation with the chosen number of trees.
    current = make(patience=10**6, max_iter=out["search"][0]["trees"], **settings[0])
    tuned = make(patience=10**6, max_iter=out["search"][order[0]]["trees"], **best)
    result = {}
    for name, model, probs_val in (("current", current, make(**settings[0]).fit(x, y, X_val=xv, y_val=yv).predict_proba(xv)[:, 1]),
                                   ("tuned", tuned, ideas["tuned"])):
        precision, recall, cuts = precision_recall_curve(yv, probs_val)
        cut = float(cuts[(2 * precision * recall / np.maximum(precision + recall, 1e-12))[:-1].argmax()])
        model.set_params(early_stopping=False).fit(xw, yw)
        p = model.predict_proba(xt)[:, 1]
        result[name] = {**describe(yt, p, band_test), "cut": cut, "f1": f1_score(yt, p >= cut),
                        "recall": float((p >= cut)[yt == 1].mean()), "precision": float(yt[p >= cut].mean())}
        result[name]["p"] = p
    out["gain_range"] = paired(yt, result["tuned"].pop("p"), result["current"].pop("p"))
    out["test"], out["best"] = result, {**best, "trees": out["search"][order[0]]["trees"]}
    print("\nTest, scored once\n", json.dumps(result, indent=1), "\nAP gain, 95% range", out["gain_range"], "\nbest", out["best"])
    (ROOT_DIR / "artifact").mkdir(exist_ok=True)
    (ROOT_DIR / "artifact" / "tuning.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
