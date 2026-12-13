# Who should the sales team call? Vehicle insurance cross-sell, end to end

[![Tests](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml/badge.svg)](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Only 12% of 381,000 health insurance customers are interested in vehicle insurance. This
project ranks them, so **calling the top 28% reaches about three in four of the interested
customers** (offline test on 95,278 untouched rows, ROC AUC 0.858).

<!-- DEMO VIDEO: after recording, drag the MP4 into this spot in GitHub's web editor. -->

**The first version reported F1 above 0.9. That was wrong:** the test data had been
resampled. On real data the same model scored 0.43.
[How I found and fixed it](docs/model-comparison.md).

| Read | For |
|---|---|
| [Model card](docs/model-card.md) | cost of a call, SHAP explanations, who the model misses |
| [System design](docs/system-design.md) | batch or real time, latency, scaling, releases, monitoring |
| [A/B test plan](docs/ab-test-plan.md) | how to prove that calls made this way sell more |
| [Data analysis](notebook/exp-notebook-2.0.ipynb) | correlations, a simple rule against the model, synthetic data |
| [Deployment screenshots](docs/deployment/) | an earlier version running on AWS |
| [Setup guide](docs/setup.md) | MongoDB, AWS, Docker and deployment |

## Try it (no cloud account needed)

```bash
git clone https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline.git
cd vehicle-insurance-mlops-pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/evaluate_local.py notebook/data.csv --save artifact/local_model.pkl
$env:LOCAL_MODEL_PATH="artifact/local_model.pkl"; python app.py
# macOS/Linux: LOCAL_MODEL_PATH=artifact/local_model.pkl python app.py
```

Open `http://localhost:5000` for the form, or send JSON to `POST /predict` to get a
probability, a decision and the model version.

## How it works

```mermaid
flowchart LR
    A[(MongoDB)] --> B[Ingest] --> C[Validate] --> D[Transform] --> E[Train]
    E --> F{Better than the<br/>current model?}
    F -- yes --> G[(S3 model)]
    F -- no --> H[Keep current model]
    G --> I[FastAPI in Docker]
    G --> J[Ranked call list]
```

- **Model:** gradient boosting with a decision threshold tuned by cross-validation. No
  resampling and no class weights, so the probabilities stay close to observed rates.
- **Promotion:** a new model must beat the current one by more than 0.02 F1 on the same
  test rows. Any error loading the current model stops the run.
- **Releases:** GitHub Actions tests every push and builds and starts the Docker image.
  The deploy workflow tags images with the commit and is built to roll back if the model
  fails to load.
- **Monitoring:** JSON request and prediction logs, and a drift report (PSI).

## Built on a course template: what I changed

The pipeline structure started from Vikash Das' MLOps course
(`vikashishere/YT-MLops-Proj1`). On top of it:

- Found and fixed the test-set leak, with a [script that reproduces it](scripts/reproduce_leakage.py).
- Replaced Random Forest with SMOTEENN by regularized gradient boosting, chosen by
  cross-validation.
- Made model promotion fail closed, added data and input validation, and tests.
- One feature encoding for training and serving, a JSON API and batch ranking.
- Model card with SHAP, cost of a call and results by age; A/B test plan; measured latency.
- A release workflow that waits for tests, and a non-root container.

## Limitations and roadmap

- **Age:** very few customers aged 25 or under, or over 65, are contacted. A real insurer
  needs a fairness and legal review.
- The model predicts interest, not purchase, and not whether a call changes anything.
- One static data snapshot, so no test on a later time period.
- **AWS resources are currently switched off.** The deploy workflow is started by hand,
  and this version of it has not run against AWS.

Next: rebuild AWS with GitHub OIDC and an instance role instead of access keys, MLflow
tracking with a model registry, scheduled drift checks with alarms, and the A/B test.

## License

MIT, see [LICENSE](LICENSE).
