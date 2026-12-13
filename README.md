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

[![30 second overview of the project](docs/video/overview-30s.gif)](docs/video/overview-30s.mp4)

*The project in 30 seconds. The [2 minute technical walkthrough](#technical-walkthrough) is at the end.*

## What is in this project

| Topic | In short |
|---|---|
| [Imbalanced data](#imbalanced-data) | 12% positives, handled with a tuned threshold instead of resampling |
| [Data leakage](#data-leakage) | Found, reproduced and fixed |
| [What the new approach improves](#what-the-new-approach-improves) | Before and after |
| [A/B testing](#ab-test-design) | How to prove the calls sell more |
| [System design](#system-design) | Batch and API, training gate, model store |
| [Deployment](#deployment-on-aws) | GitHub Actions, Docker, ECR, EC2, S3, rollback |
| [Scalability and monitoring](#scalability-and-monitoring) | Measured latency, logs, drift report |
| [Limitations and future work](#limitations) | What it cannot do, and what comes next |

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

## Imbalanced data

**The problem.** Only 12.3% of customers are interested. Always answering "no" gives 88%
accuracy and finds nobody, so accuracy is not used. The model is judged by average
precision, ROC AUC, recall and lift.

**What I tried, and what I kept.**

| Method | Result | Decision |
|---|---|---|
| Class weights | Cross-validated average precision 0.369 against 0.372 without; probabilities much worse (Brier 0.172 against 0.087) | Not used |
| SMOTEENN (the first version) | Test average precision 0.350 against 0.370 now, though the algorithm changed too | Not used |
| Synthetic rows added to training | Average precision 0.368 against 0.371 | Not used |
| **Natural data and a tuned threshold** | ROC AUC 0.858, average precision 0.371 | **Used** |

**Why precision and F1 look modest.** The customer attributes do not separate interested
customers well enough: among people who look alike, most still say no. Reaching 76% of interested
customers means calling about 28%, which gives precision 0.33 and F1 0.46. Average
precision of 0.37 is three times what random ranking gives (0.12).

**Two thresholds, two uses.** The app's yes/no answer uses a threshold tuned for F1 on the
training data. For planning calls, the [model card](docs/model-card.md) shows a cut-off
based on the cost of a call, using assumed costs.

Full comparison: [docs/model-comparison.md](docs/model-comparison.md). Exploration:
[notebook/exp-notebook-2.0.ipynb](notebook/exp-notebook-2.0.ipynb).

## Data leakage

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

## What the new approach improves

| | Before | Now |
|---|---|---|
| Evaluation | F1 0.933 on a resampled test set | Measured on an untouched test set |
| Model | Random Forest with SMOTEENN | Regularized gradient boosting, tuned threshold |
| Test average precision | 0.350 | 0.370 |
| Test precision / recall | 0.276 / 0.932 | 0.329 / 0.762 (fewer wasted calls, more missed customers) |
| Training speed | Random forest | Gradient boosting, more than 10 times faster in cross-validation |
| Model promotion | Accepted a new model if the old one failed to load | Same test rows, minimum gain, stops on any error |
| Serving | Model downloaded on every request | Loaded once |
| Training access | Public web route | Separate job, not in the web app |
| Releases | One `latest` tag, no tests | Tests first, commit-tagged images, rollback |

## A/B test design

The model predicts who is interested, not whether a call changes anything. Proving that
needs an experiment:

| Group | Who | Action |
|---|---|---|
| A | Top of the model's ranking | Call |
| B | Customers picked the current way | Call |
| Holdout | Random 10% of each | No call |

- **Primary metric:** policies sold per 100 selected customers within 60 days.
- **Guardrails:** complaints, opt-outs, mix by age and gender.
- **Sample size** (5% significance, 80% power): at 5% baseline conversion, 8,158 customers
  per group to detect a 20% relative lift.

Full plan, including when to stop: [docs/ab-test-plan.md](docs/ab-test-plan.md). It has not
been run; it needs a real campaign.

## System design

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

| Decision | Why |
|---|---|
| Batch scoring first, API for single lookups | A sales team works from a list, and customer data changes slowly |
| One feature encoding for training and serving | They cannot drift apart |
| A new model needs a gain above 0.02 F1 on the same test rows | Stops silent regressions |
| Any error loading the current model stops the run | Never replaces a model it could not compare with |
| No feature store, streaming or Kubernetes | Eight stable attributes and 381,000 rows do not need them |

`POST /predict` returns a probability, a decision and the model version. `GET /ready`
confirms the model is loaded. Full design with failure modes, service targets and build
order: [docs/system-design.md](docs/system-design.md).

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

## Scalability and monitoring

| Measured | Result |
|---|---|
| One API process | About 135 requests/s, p95 about 42 ms with 4 concurrent clients |
| Tuning | One model thread per request raised throughput from 97 to 136 requests/s |
| Batch | 381,109 customers scored and ranked in about 6 seconds |

Measured on a desktop, not in the cloud. The API keeps no state, so it can scale by adding
containers behind a load balancer (designed, not load-tested).

| Monitoring | Today | Next |
|---|---|---|
| Latency and errors | JSON request log with a request ID | CloudWatch dashboard and alarms |
| Model behaviour | JSON prediction log with model version | Alert when the share of "yes" shifts |
| Input drift | PSI report: `python scripts/drift_report.py old.csv new.csv` | Run it on a schedule |
| Business result | Not available | Lift measured from real call outcomes |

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

## Limitations

- **Age:** very few customers aged 25 or under, or over 65, are contacted. A real insurer
  needs a fairness and legal review.
- The model predicts interest, not purchase, and not whether a call changes anything.
- One static data snapshot, so no test on a later time period.
- The AWS resources are currently switched off.

## Future work

1. **MLflow** for experiment tracking and a model registry with numbered versions.
2. Set up AWS again with GitHub OIDC and an instance role instead of access keys.
3. CloudWatch alarms, scheduled drift checks and a nightly scoring job.
4. Capture call outcomes, then run the A/B test.
5. Two containers behind a load balancer with autoscaling.

## Documents

- [Model card](docs/model-card.md): cost of a call, SHAP explanations, results by age
- [Model comparison](docs/model-comparison.md) and [data analysis notebook](notebook/exp-notebook-2.0.ipynb)
- [Setup guide](docs/setup.md)

## Technical walkthrough

Two minutes on the pipeline, evaluation, fairness audit and releases.

[![2 minute technical walkthrough](docs/video/technical-2min.gif)](docs/video/technical-2min.mp4)

## License

MIT, see [LICENSE](LICENSE).
