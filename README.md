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

*The project in 30 seconds. The [2 minute walkthrough](#technical-walkthrough) is at the end.*

## Results

Offline test on 95,278 customers the model never saw during training. "Interested" means
the customer said so, not that they bought.

| ROC AUC | Average precision | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.858 | 0.369 | 0.762 | 0.329 | 0.459 |

Recall, precision and F1 describe the app's yes/no answer. The chart below shows what
happens at other call budgets.

![Call budget](docs/figures/call_budget.png)

- Calling the top 28% reaches about **75%** of interested customers. A simple rule ("not
  insured and had vehicle damage") reaches 57% with the same number of calls.
- The top 10% are **3.25 times** more likely to be interested than average.

## How it works

```mermaid
flowchart LR
    A[(MongoDB)] --> B[Ingest] --> C[Validate] --> D[Transform] --> E[Train]
    E --> F{Better than the<br/>current model?}
    F -- yes --> G[(S3 model)]
    F -- no --> H[Keep current model]
    G --> I[FastAPI in Docker]
    G --> J[Ranked call list]
    I --> K[Logs]
```

The app takes a customer's details and returns a probability, a yes/no answer and the
model version. A script ranks a whole customer file.

## What I fixed

### Data leakage

The first version added artificial customers to the **test set** (a method called
SMOTEENN). Half the test rows became "interested" instead of 12%, so scores looked great.

| Setup | F1 |
|---|---|
| Before: old model, altered test set | 0.933 (not valid) |
| Same old model, real test set | 0.425 |
| Now: current model, real test set | 0.459 |

You can reproduce this with [one script](scripts/reproduce_leakage.py).

### Imbalanced data

Always answering "no" is 88% accurate and finds nobody, so accuracy is not used.

| Tried | Outcome |
|---|---|
| Class weights | Ranking no better, probabilities much worse. Not used. |
| SMOTEENN | Slightly worse ranking. Not used. |
| Synthetic customers | No gain. Not used. |
| **Real data with a tuned yes/no threshold** | **Used** |

F1 stays modest because similar-looking customers often answer differently. Details:
[model comparison](docs/model-comparison.md).

### What else is better now

| Before | Now |
|---|---|
| A new model was accepted if the old one failed to load | It must beat the old one on the same data; any error stops the run |
| The model was downloaded on every request | Loaded once |
| Anyone could start training from the web page | Training is a separate job |
| Releases had no tests and no way back | Tests first, numbered images, automatic rollback |

## Design, scale and experiments

- **System design:** nightly ranked list for the sales team, API for single lookups. One
  process handled about 135 requests per second on a desktop, and 381,000 customers are
  scored in about 6 seconds. [Design, scaling and monitoring](docs/system-design.md)
- **A/B test (planned, not run):** call the model's top customers against the current
  method, with a group that gets no call. [Test plan and sample sizes](docs/ab-test-plan.md)
- **Model card:** what each prediction is based on, the cost of a call, and who the model
  misses. [Model card](docs/model-card.md)

## Deployment on AWS

GitHub Actions builds a Docker image, stores it in Amazon ECR and runs it on EC2. The model
is kept in S3.

**Status:** an earlier version ran on AWS, shown below. AWS is switched off for now, and
the new release workflow has not yet run there.

| Deployment job | App served from EC2 |
|---|---|
| ![GitHub Actions deployment](docs/deployment/github-actions-deploy.png) | <img src="docs/deployment/app-on-ec2.png" alt="App on EC2" width="260"> |

| EC2 instance | Images in ECR | Model in S3 |
|---|---|---|
| ![EC2 instance](docs/deployment/ec2-instance.png) | ![ECR images](docs/deployment/ecr-images.png) | ![S3 model](docs/deployment/s3-model.png) |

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

Then open `http://localhost:5000`. For MongoDB and AWS, see the [setup guide](docs/setup.md).

## Limits and next steps

- Very few customers aged 25 or under, or over 65, are called. A real insurer would need a
  fairness and legal review.
- The model predicts interest, not whether a call changes anything.
- The data is one snapshot, so it is not tested on a later period.

Next: MLflow for experiment tracking and model versions, AWS set up again without
long-lived keys, alarms and scheduled drift checks, then the A/B test.

## Words used here

| Word | Meaning |
|---|---|
| ROC AUC | How well the model ranks: 0.5 is guessing, 1 is perfect |
| Average precision | Ranking quality when positives are rare; guessing scores 0.12 here |
| Recall / precision | Share of interested customers found / share of calls that reach one |
| F1 | One number combining recall and precision |
| Data leakage | Test data influenced in a way that makes scores look better than reality |
| Drift | New data no longer looks like the training data |

## Technical walkthrough

Two minutes on the pipeline, evaluation, fairness and releases.

[![2 minute technical walkthrough](docs/video/technical-2min.gif)](docs/video/technical-2min.mp4)

## License

MIT, see [LICENSE](LICENSE).
