
# Vehicle Insurance Data Pipeline (End-to-End MLOps)

## Project Summary

Imagine an insurance company with thousands of customers. It wants to understand who might be interested in vehicle insurance. I built a system that uses past customer data to predict possible interest. The challenge was not only making a prediction, but organizing the data and making the model usable outside a notebook.

The project prepares information, trains and checks a model, then makes predictions available through an application. I also worked with Docker, automated checks, and cloud deployment tools. I learned how the different parts of a machine learning project fit together, from raw data to a working service. These predictions support analysis, not insurance eligibility decisions.

---

## Technical Documentation


[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](Dockerfile)
[![AWS](https://img.shields.io/badge/AWS-S3%20%7C%20ECR%20%7C%20EC2-orange.svg)](#-deployment-aws-ecr--ec2)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-black.svg)](#-cicd-github-actions)

An end-to-end **MLOps project** that demonstrates a modular learning pipeline for **vehicle insurance response prediction** — from data ingestion (MongoDB) to training/evaluation, model versioning (S3), and deployment (Docker + GitHub Actions + AWS EC2).

> Recruiter-friendly goal: if you skim only this README, you should still understand **what the project does**, **how it’s built**, and **how to run it**.

---

## 🔎 What’s inside (high level)

- **Modular pipeline**: ingestion → validation → transformation → training → evaluation → pusher  
- **Config-driven** with YAML schema checks
- **Artifact & model management** (local `artifact/` + cloud S3)
- **Example deployment** using **Docker**, **AWS ECR/EC2**, and **GitHub Actions**
- **Web app** for predictions, plus a token-protected training endpoint

---

## 📌 Table of Contents

- [Architecture](#-architecture)
- [Repo Structure](#-repo-structure)

- [Documentation Files](#-documentation-files)
- [Pipeline Stages](#-pipeline-stages)
- [Cloud-free local model evaluation](#cloud-free-local-model-evaluation)
- [Cloud-backed quickstart](#cloud-backed-quickstart)
- [Docker](#-docker)
- [CI/CD (GitHub Actions)](#-cicd-github-actions)
- [Deployment (AWS ECR + EC2)](#-deployment-aws-ecr--ec2)
- [Testing Utilities](#-testing-utilities)
- [Roadmap](#-roadmap)
- [Acknowledgements](#-acknowledgements)
- [License](#-license)

---

## 📚 Documentation Files

If you want the detailed build-notes / step-by-step project journey:

- `PROJECT_STRUCTURE.md` — full structure, stage-wise breakdown, and diagrams
- `project_flow.txt` / `workflow.txt` — detailed end-to-end setup checklist

## 🏗️ Architecture

### Data + model flow

```mermaid
flowchart LR
    A[MongoDB Atlas<br/>Vehicle Insurance Data] --> B[Data Ingestion]
    B --> C[Data Validation<br/>schema.yaml]
    C --> D[Data Transformation<br/>preprocessing.pkl]
    D --> E[Model Trainer<br/>model.pkl]
    E --> F[Model Evaluation<br/>metrics/report]
    F -->|if improved| G[Model Pusher<br/>S3 / ECR-ready]
    G --> H[Prediction Service<br/>Web App / API]
````

### Why this design?

* **Separation of concerns**: each stage lives in its own component.
* **Reproducibility**: artifacts are saved per run, and the “best” model can be pulled from S3.
* **Deployability**: the same code runs locally, in Docker, and on EC2 via CI/CD.

---

## 🧰 Tech stack

* **Language**: Python (3.10+ recommended)
* **ML**: scikit-learn (gradient boosting), pandas, NumPy
* **Storage**: MongoDB Atlas (dataset), AWS S3 (model registry/artifacts)
* **Serving**: Python web app + HTML templates (see `templates/`, `static/`)
* **DevOps/MLOps**: Docker, GitHub Actions, AWS ECR, AWS EC2 (self-hosted runner)

---

## 📁 Repo Structure

### Root-level

* `app.py` — web application (prediction UI/API)
* `demo.py` — runs the training pipeline end-to-end
* `Dockerfile` / `.dockerignore` — containerization
* `requirements.txt` / `pyproject.toml` / `setup.py` — dependency & packaging setup
* `config/` — configuration files (e.g., schema)
* `notebook/` — EDA + data upload notebooks
* `templates/`, `static/` — UI assets
* `.github/workflows/` — CI/CD pipelines
* `test_utilities/` — quick scripts for infrastructure sanity checks

### Source code (`src/`)

Typical layout:

```
src/
  components/          # pipeline steps (ingest, validate, transform, train, eval, push)
  pipeline/             # training + prediction orchestration
  configuration/       # MongoDB connection, settings
  data_access/         # data fetch/read layer
  cloud_storage/       # S3 model/artifact handling
  entity/              # config & artifact dataclasses
  utils/               # helpers (IO, metrics, schema checks, etc.)
  logger/              # logging setup
  exception/           # custom exception handling
```

---

## 🧩 Pipeline stages

1. **Data Ingestion**
   Pull data from **MongoDB**, create train/test splits, write artifacts.

2. **Data Validation**
   Validate columns/types against `config/schema.yaml`, basic integrity checks.

3. **Data Transformation**
   Feature engineering + preprocessing; save transformer (`preprocessing.pkl`).

4. **Model Training**
   Train gradient boosting with a tuned decision threshold; save model (`model.pkl`) + training metadata.

5. **Model Evaluation**
   Score the new model and the current S3 model on the same test rows. Accept only
   an F1 gain above 0.02; any error while loading the current model stops the run.

6. **Model Pusher**
   If performance improves, push the trained model to **AWS S3** as the new best version.

7. **Serving**
   The web app loads the latest model and provides:

   * prediction UI/API
   * `POST /train` to run training. It is disabled unless `TRAIN_TOKEN` is set, and
     needs that value in the `X-Train-Token` header. The deployment workflow does
     not set it.

---

## Cloud-free local model evaluation

You can train and evaluate a model locally without MongoDB, AWS credentials, or
an S3 bucket. The repository includes `notebook/data.csv`. This standalone
evaluation does not run the MongoDB-to-S3 pipeline, publish a model, or start
the web application.

From the repository root, create an environment and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt

# Train and evaluate using the included CSV
python scripts/evaluate_local.py notebook/data.csv
```

The script uses a reproducible 75/25 stratified split (`random_state=42`), fits
preprocessing and the model on the training rows, and scores the untouched test
rows. The pipeline also uses this test split for its minimum F1 and for comparing
models, so repeated tuning against it would bias the score. Compare candidates
with cross-validation on the training rows instead:

```bash
python scripts/compare_models.py
```

### Results

Offline estimates on 95,278 test rows of `notebook/data.csv`, of which 12.3%
responded. They are not evidence of production performance.

| Model | F1 | Precision | Recall | Average precision | ROC AUC | Precision in top 10% |
|---|---|---|---|---|---|---|
| Gradient boosting, tuned threshold (current) | 0.459 | 0.328 | 0.763 | 0.370 | 0.858 | 0.398 |
| Random forest with SMOTEENN (previous) | 0.426 | 0.276 | 0.932 | 0.350 | 0.850 | not measured |
| Logistic regression (baseline) | | | | 0.323 | 0.838 | 0.355 |
| Random outreach | | | | 0.123 | 0.500 | 0.123 |

"Interested" means `Response = 1`: the customer said they are interested, not
that they bought. Contacting the top 10% ranked by the model finds interested
customers at 3.25 times the random rate. Using the tuned threshold, it finds 76%
of them while contacting 28% of all customers.

## Why the earlier scores were higher

Earlier versions reported F1 above 0.9. That was a measurement error. SMOTEENN
was applied to the test set as well as the training set, which adds synthetic
positive rows until about half the test set is positive, and removes rows that
are hard to classify. Run `python scripts/reproduce_leakage.py`:

| Setup | Interested in test data | F1 | Precision | Recall |
|---|---|---|---|---|
| Old model, resampled test (the old claim) | 52.6% | 0.933 | 0.885 | 0.986 |
| Old model, real test | 12.3% | 0.425 | 0.276 | 0.932 |
| Current model, real test | 12.3% | 0.459 | 0.328 | 0.763 |
| Current model, resampled test (misleading) | 52.6% | 0.871 | 0.932 | 0.818 |
| Resample everything, then split (also wrong) | 51.9% | 0.932 | 0.884 | 0.986 |

The same old model falls from 0.933 to 0.425 when it meets real data. The test
set has to look like the customers the model will score, who are 12% interested.

- imbalanced-learn, the library that provides SMOTE, lists resampling before the
  split as a [common pitfall](https://imbalanced-learn.org/stable/common_pitfalls.html),
  notes that resampling the train and test partitions is equivalent, and says the
  model should be tested on the natural imbalanced dataset.
- scikit-learn: ["Test data should never be used to make choices about the model"](https://scikit-learn.org/stable/common_pitfalls.html)
  and preprocessing is fitted on training data only.

## Design decisions

| Decision | Why |
|---|---|
| No resampling | Probabilities stay close to observed rates (Brier 0.087 against 0.108 for the base rate). |
| Threshold tuned by cross-validation | With 12% positives, the default 0.5 answers "no" for almost everyone. scikit-learn warns [not to tune the threshold on the data that trained the classifier](https://scikit-learn.org/stable/modules/classification_threshold.html). |
| Judge by average precision, ROC AUC, recall and lift, not accuracy | Always answering "no" scores 88% accuracy and finds nobody. |
| Gradient boosting | Best cross-validated average precision (0.372 against 0.353 for the previous forest with SMOTEENN). XGBoost, LightGBM and CatBoost were about equal, so no extra dependency. |
| Original 11 features | Interactions, frequency counts, group aggregates, bins and target encoding did not improve cross-validation. |
| Promotion fails closed | A new model is compared on the same rows and needs a gain above 0.02; an error never counts as "no current model". |

## Limitations

- **Age and gender are model inputs, and results differ by group.** On the test
  rows the model contacts 1.5% of customers aged 25 or under and 2.5% of those
  over 65, finding 11% and 9% of the interested ones. It contacts 23% of women
  and 33% of men. A real insurer would need a legal and fairness review first.
- It predicts who says they are interested, not who is persuaded by a call.
- The data is one static snapshot, so there is no test on a later time period.
- The cloud pipeline has not been verified end to end after these changes.

## Scaling and monitoring (planned, not built)

- Run two or more stateless API containers behind a load balancer, and run
  training as a separate scheduled job.
- Watch latency, errors, input drift (PSI) and the share of predicted "yes".
  Recheck quality when real outcomes arrive. A drift alert starts a review, not
  an automatic deployment.

---

## Cloud-backed quickstart

The following steps run the cloud-backed training pipeline and serving app.
Unlike the local evaluation above, they require a MongoDB dataset and AWS S3
access for model evaluation/storage.

### 1) Clone + install

```bash
git clone https://github.com/ShalinVachheta017/Vehicle-Insurance-DataPipeline-MLops-.git
cd Vehicle-Insurance-DataPipeline-MLops-

# Create env (conda example)
conda create -n VehiInsure python=3.10 -y
conda activate VehiInsure

pip install -r requirements.txt
```

### 2) Set environment variables

Create a `.env` file (or export vars in your terminal):

```bash
# MongoDB
MONGODB_URL="mongodb+srv://<user>:<password>@<cluster>/?retryWrites=true&w=majority"

# AWS (for S3 / ECR workflows)
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
AWS_DEFAULT_REGION="us-east-1"
```

This configuration is for `demo.py`, `POST /train`, and prediction through the
cloud-backed model store. For local training/evaluation without cloud access,
use the previous section instead.

### 3) Push / verify data in MongoDB (one-time)

Use the notebooks inside `notebook/` to upload the dataset to MongoDB Atlas.

### 4) Run training pipeline

```bash
python demo.py
```

Artifacts will be generated under `artifact/`.

### 5) Run the web app

```bash
python app.py
```

Open:

* Local: `http://localhost:5000`
* Docker/EC2: `http://<public-ip>:5000`

---

## 🐳 Docker

### Build

```bash
docker build -t vehicle-insurance-mlops:latest .
```

### Run

Run the container:

```bash
docker run --env-file .env -p 5000:5000 vehicle-insurance-mlops:latest
```

Then open: `http://localhost:5000`

---

## 🔁 CI/CD (GitHub Actions)

This repo includes CI/CD workflows that typically:

1. build a Docker image
2. authenticate to AWS
3. push the image to **ECR**
4. deploy/run on **EC2** (often via a self-hosted runner)

### Required GitHub Secrets (typical)

* `AWS_ACCESS_KEY_ID`
* `AWS_SECRET_ACCESS_KEY`
* `AWS_DEFAULT_REGION`
* `ECR_REPO` (ECR repository URI/name)
* `MONGODB_URL`

---

## ☁️ Deployment (AWS ECR + EC2)

High-level steps:

1. **Create AWS resources**

   * IAM user with permissions for ECR + EC2 + S3 (or scoped policies)
   * ECR repository (for Docker image)
   * S3 bucket (for model registry/artifacts)

2. **Prepare EC2**

   * install Docker
   * connect EC2 as **self-hosted GitHub Actions runner**
   * open inbound rule for port **5000** (Custom TCP, 0.0.0.0/0)

3. **Deploy**

   * push a commit → GitHub Actions builds & deploys
   * access app at: `http://<EC2_PUBLIC_IP>:5000`

---

## 🧪 Testing utilities

From the repository root:

```bash
python test_utilities/test_aws_connection.py
python test_utilities/check_s3_bucket.py
```

Use these to quickly verify AWS connectivity and bucket access.

The unit tests need no cloud access:

```bash
pip install httpx
python -m unittest discover tests
```

---

## 🛣️ Roadmap

* Add **model monitoring** (drift + performance logging)
* Add **experiment tracking** (e.g., MLflow)
* Add **data/versioning** (e.g., DVC) and reproducible dataset snapshots
* Make the deployment job depend on the tests, and tag images with the commit SHA
* Add **structured model registry** versioning in S3 (tags/metadata)

---

## 🙏 Acknowledgements

Project structure and learning flow are inspired by Vikash Das’ YouTube MLOps series and reference implementation.

* Reference repo: `vikashishere/YT-MLops-Proj1`
* Playlist: “The Ultimate MLOPS Course”

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
