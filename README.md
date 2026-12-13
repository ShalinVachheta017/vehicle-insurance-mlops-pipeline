# Who should the sales team call? Vehicle insurance cross-sell, end to end

[![Tests](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml/badge.svg)](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-tested%20in%20CI-blue.svg)](Dockerfile)
[![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20ECR%20%7C%20EC2-orange.svg)](#deployment-on-aws)

Only 12% of 381,000 health insurance customers are interested in vehicle insurance. This
project ranks them, so **calling the top 28% reaches about three in four of the interested
customers**.

**Stack:** Python, scikit-learn, FastAPI, MongoDB, Docker, GitHub Actions, AWS (S3, ECR, EC2).

## Watch

| [![30 second overview](docs/video/overview-30s.jpg)](docs/video/overview-30s.mp4) | [![2 minute technical walkthrough](docs/video/technical-2min.jpg)](docs/video/technical-2min.mp4) |
|---|---|
| **30 seconds:** problem, result, stack | **2 minutes:** pipeline, evaluation, fairness, releases |

The videos have captions and music; a voice track is still to be added.

## Results

Offline estimates on 95,278 test rows that training never saw. `Response = 1` means the
customer said they are interested, not that they bought.

| ROC AUC | Average precision | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.858 | 0.369 | 0.762 | 0.329 | 0.459 |

- The top 10% of the ranking are **3.25 times** more likely to be interested than average.
- Calling 28% of customers reaches about 75% of the interested ones. A two-condition rule
  ("not insured and had vehicle damage") reaches 57% with the same number of calls.
- Predicted probabilities match observed rates to within 0.01 in every tenth.

![Call budget](docs/figures/call_budget.png)

## How I checked the results: class imbalance and data leakage

**The problem.** Only 12.3% of customers are interested. Always answering "no" gives 88%
accuracy and finds nobody, so accuracy is not used. The model is judged by average
precision, ROC AUC, recall and lift.

**Data leakage: found, reproduced, fixed.** The first version applied SMOTEENN to the test
set as well as the training set. That made the test set easy: 52.6% of its rows were
"interested" instead of the real 12.3%.

| Setup | Interested in test data | F1 |
|---|---|---|
| Before: old model, resampled test set | 52.6% | 0.933 (not valid) |
| Same old model, real test set | 12.3% | 0.425 |
| After: current model, real test set | 12.3% | 0.459 |

The same model drops from 0.933 to 0.425 on real data. Nothing is resampled now. Reproduce
it with `python scripts/reproduce_leakage.py` (needs `pip install imbalanced-learn`).

**Balancing the classes: what I tried, and what I kept.**

| Method | Result | Decision |
|---|---|---|
| Class weights | Cross-validated average precision 0.369 against 0.372 without; probabilities much worse (Brier 0.172 against 0.087) | Not used |
| SMOTEENN (the first version) | Test average precision 0.350 against 0.370 now, though the algorithm changed too | Not used |
| Synthetic rows added to training | Average precision 0.368 against 0.371 | Not used |
| **Natural data and a tuned threshold** | ROC AUC 0.858, average precision 0.371 | **Used** |

**Why precision and F1 look modest.** The customer attributes do not separate buyers well
enough: among people who look alike, most still say no. Reaching 76% of interested
customers means calling about 28%, which gives precision 0.33 and F1 0.46. Average
precision of 0.37 is three times what random ranking gives (0.12).

**Two thresholds, two uses.** The app's yes/no answer uses a threshold tuned for F1 on the
training data. For planning calls, the [model card](docs/model-card.md) shows a cut-off
based on the cost of a call, using assumed costs.

Full comparison: [docs/model-comparison.md](docs/model-comparison.md). Exploration:
[notebook/exp-notebook-2.0.ipynb](notebook/exp-notebook-2.0.ipynb).

## How it works

```mermaid
flowchart LR
    A[(MongoDB)] --> B[Ingest] --> C[Validate] --> D[Transform] --> E[Train]
    E --> F{Better than the<br/>current model?}
    F -- yes --> G[(S3 model)]
    F -- no --> H[Keep current model]
    G --> I[FastAPI in Docker]
    G --> J[Ranked call list]
    I --> K[Request and prediction logs]
```

- **Model:** gradient boosting with a decision threshold tuned by cross-validation.
- **Promotion:** a new model must beat the current one by more than 0.02 F1 on the same
  test rows. Any error loading the current model stops the run.
- **One encoding** for training, evaluation and serving, so they cannot drift apart.
- **API:** `POST /predict` returns a probability, a decision and the model version.
  `GET /ready` confirms the model is loaded.

## Monitoring and scale

| What | Today |
|---|---|
| Latency and errors | JSON request log with a request ID |
| Model behaviour | JSON prediction log: probability, decision, model version |
| Input drift | `python scripts/drift_report.py reference.csv current.csv` (PSI) |
| Throughput | About 135 requests/s from one process (measured on a desktop) |
| Batch | 381,109 customers scored and ranked in about 6 seconds |

Dashboards, alarms, autoscaling and scheduled drift checks are designed but not built:
see the [system design](docs/system-design.md).

## Deployment on AWS

GitHub Actions builds the image, pushes it to **Amazon ECR**, and an **EC2** self-hosted
runner runs it. The model is stored in **S3**.

**Status:** an earlier version ran on AWS (screenshots below). The resources are switched
off for now and will be set up again; the current release workflow, with tests first,
commit-tagged images and rollback, has not yet run against AWS.

| Deployment job | App served from EC2 |
|---|---|
| ![GitHub Actions deployment](docs/deployment/github-actions-deploy.png) | <img src="docs/deployment/app-on-ec2.png" alt="App on EC2" width="260"> |

| EC2 instance | Images in ECR | Model in S3 |
|---|---|---|
| ![EC2 instance](docs/deployment/ec2-instance.png) | ![ECR images](docs/deployment/ecr-images.png) | ![S3 model](docs/deployment/s3-model.png) |

Setup steps: [docs/setup.md](docs/setup.md).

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

Then open `http://localhost:5000`.

## Built on a course template: what I changed

The pipeline structure started from Vikash Das' MLOps course
(`vikashishere/YT-MLops-Proj1`). On top of it:

- Found and fixed the test-set leak, with a [script that reproduces it](scripts/reproduce_leakage.py).
- Replaced Random Forest with SMOTEENN by regularized gradient boosting.
- Made model promotion fail closed; added data and input validation, and tests.
- One feature encoding, a JSON API and batch ranking.
- [Model card](docs/model-card.md) with SHAP, cost of a call and results by age.
- [A/B test plan](docs/ab-test-plan.md), [system design](docs/system-design.md) and measured latency.
- A release workflow that waits for tests, and a non-root container.

## Limitations and roadmap

- **Age:** very few customers aged 25 or under, or over 65, are contacted. A real insurer
  needs a fairness and legal review.
- The model predicts interest, not purchase, and not whether a call changes anything.
- One static data snapshot, so no test on a later time period.

Next: set up AWS again with GitHub OIDC and an instance role instead of access keys,
CloudWatch alarms, scheduled drift checks and nightly scoring, MLflow with a model
registry, and the A/B test.

## License

MIT, see [LICENSE](LICENSE).
