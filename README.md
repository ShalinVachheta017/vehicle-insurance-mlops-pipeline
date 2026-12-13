# Which customers should we call? A vehicle insurance project

[![Tests](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml/badge.svg)](https://github.com/ShalinVachheta017/vehicle-insurance-mlops-pipeline/actions/workflows/tests.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-tested%20in%20CI-blue.svg)](Dockerfile)
[![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20ECR%20%7C%20EC2-orange.svg)](#running-on-aws)

**Shalin Vachheta** · ML / MLOps engineer · Siegen, Germany · available from January 2027  
[LinkedIn](https://www.linkedin.com/in/shalin-vachheta/) · [Portfolio](https://shalinvachheta017.github.io/ShalinV_Portfolio/) ([Deutsch](https://shalinvachheta017.github.io/ShalinV_Portfolio/de/))

An insurance company has 381,000 health insurance customers. It wants to sell them car
insurance too. But only 12 out of 100 are interested.

My model sorts all customers, from most likely to least likely. **If the sales team calls
only the first 28 out of 100, they reach about 75% of the interested customers.**

**Why it matters:** a company cannot call everyone. A good list means fewer wasted calls.

**Tools:** Python, scikit-learn, FastAPI, MongoDB, Docker, GitHub Actions, AWS (S3, ECR, EC2).

[![Short video: the project in 30 seconds](docs/video/overview-30s.gif)](docs/video/overview-30s.mp4)

*The project in 30 seconds. A [2 minute video](#2-minute-video) is at the end.*

## Data

[Health Insurance Cross Sell Prediction](https://www.kaggle.com/datasets/anmolkumar/health-insurance-cross-sell-prediction)
by Anmol Kumar on Kaggle, licence GPL 2 (as shown by Kaggle). It has 381,109 customers.

## Results

I split the 381,109 customers into two groups:

- **285,831 customers (75%)** to train the model
- **95,278 customers (25%)** to test it. The model never saw them during training.

All results below come from the test group.

| What I measured | Result | What it means |
|---|---|---|
| Recall | 76% | It finds 76 of 100 interested customers |
| Precision | 33% | 33 of 100 calls reach an interested customer |
| F1 | 0.46 | One number that combines recall and precision |
| ROC AUC | 0.86 | How well it sorts customers (0.5 is guessing, 1.0 is perfect) |

![Chart: how many interested customers we reach when we call more people](docs/figures/call_budget.png)

- A simple rule ("no insurance yet, and the car had damage before") reaches only 57% with
  the same number of calls.
- Take the first 10% of the list. These customers say "interested" 3 times more often than average.

"Interested" means the customer said yes to a question. It does not mean they bought.

**The model is only a little better than a simple one.** A basic model (logistic regression)
gets ROC AUC 0.84 to 0.85 (it depends on how the data is prepared), and my model gets 0.86. Most of the information is in two facts: does the
customer already have insurance, and was the car damaged before. So the main value of this
project is honest testing and a clear call list, not a complex model.

## How it works

```mermaid
flowchart LR
    A[(Database)] --> B[Load data] --> C[Check data] --> D[Prepare data] --> E[Train model]
    E --> F{Better than the<br/>old model?}
    F -- yes --> G[(Save new model)]
    F -- no --> H[Keep old model]
    G --> I[Web app]
    G --> J[Call list]
```

1. The data comes from MongoDB, a database.
2. The program checks the data and trains a model.
3. A new model is used only if it is better than the old one.
4. The web app answers for one customer: yes or no, and how likely (for example 43%).
5. A script makes a sorted call list for all customers.

**The limit for "yes".** The model gives a number, for example 0.30. The app says "yes" above
a limit. The program finds this limit inside the training data: each time, one part of the
training data is kept aside, and the limit is checked on that part (cross-validation). The
test group is never used for this.

## A mistake I found and fixed

The first version showed a very good score. It was wrong.

Only 12% of customers are interested. To help the model learn, the program made extra
"interested" customers (a method called SMOTEENN). The mistake: it also did this in the
**test data**. So half of the test customers were "interested". The test became too easy.

| | F1 score |
|---|---|
| Old model, changed test data | 0.93 (wrong) |
| Old model, real test data | 0.43 |
| New model, real test data | 0.46 |

This is called **data leakage**. You can see it yourself with
[this script](scripts/reproduce_leakage.py).

## Few interested customers: what I tried

If a model always says "no", it is right 88% of the time. But it finds nobody. So I do not
use accuracy.

| Method | Result |
|---|---|
| Give interested customers more weight | Not better. Not used. |
| Make extra interested customers (SMOTEENN) | A little worse. Not used. |
| Make artificial data | Not better. Not used. |
| **Use real data and choose a better limit for "yes"** | **Used** |

More details: [model comparison](docs/model-comparison.md).

## What is better now

| Before | Now |
|---|---|
| A new model was accepted even if the old one had an error | If there is an error, everything stops |
| The app downloaded the model for every request | The app loads it one time |
| Anyone could start training from the website | Training runs separately |
| No tests before release | Tests run first. A bad release can be undone |

## Speed, testing with real customers, and fairness

- **Speed:** on my computer, the app answers about 135 requests per second. Scoring all
  381,000 customers takes about 6 seconds.
- **Design and monitoring:** how to grow the system and watch it for problems.
  [System design](docs/system-design.md)
- **A/B test (a plan, not done yet):** call one group chosen by the model and one group
  chosen the old way. Then compare the sales. [A/B test plan](docs/ab-test-plan.md)
- **Model card:** why the model says yes or no, what a call costs, and which customers it
  misses. [Model card](docs/model-card.md)

## Running on AWS

GitHub Actions packs the app with Docker. It saves the package in Amazon ECR and runs it on
an Amazon EC2 server. The model is stored in Amazon S3.

**Today AWS is switched off.** The pictures below are from an **older version** (January
2026). They show the old form and the old release steps. The new release steps have not run
on AWS yet.

| Release on GitHub (older version) | App on the AWS server (older version) |
|---|---|
| ![GitHub Actions release](docs/deployment/github-actions-deploy.png) | <img src="docs/deployment/app-on-ec2.png" alt="App on the AWS server" width="260"> |

| Server (EC2) | App packages (ECR) | Saved model (S3) |
|---|---|---|
| ![EC2 server](docs/deployment/ec2-instance.png) | ![ECR packages](docs/deployment/ecr-images.png) | ![S3 model](docs/deployment/s3-model.png) |

## Try it on your computer

You do not need AWS or a database.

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

Then open `http://localhost:5000` in your browser. For the database and AWS, see the
[setup guide](docs/setup.md).

## Limits

- The model almost never picks customers aged 25 or younger, or older than 65. A real
  company must check if this is fair and legal.
- It tells who is interested. It does not tell if a phone call changes their decision.
- The data is from one point in time. I could not test it on later data.

## Next steps

1. Use MLflow to record experiments and model versions.
2. Set up AWS again, in a safer way.
3. Add automatic warnings and regular data checks.
4. Do the A/B test with real customers.

## 2 minute video

[![Video: the full project in 2 minutes](docs/video/technical-2min.gif)](docs/video/technical-2min.mp4)

## Contact

**Shalin Vachheta**, ML / MLOps engineer, Siegen, Germany. Available from January 2027.
[LinkedIn](https://www.linkedin.com/in/shalin-vachheta/) · [Portfolio](https://shalinvachheta017.github.io/ShalinV_Portfolio/) ([Deutsch](https://shalinvachheta017.github.io/ShalinV_Portfolio/de/))

## License

The code is MIT, see [LICENSE](LICENSE). The data has its own licence, see [Data](#data).
