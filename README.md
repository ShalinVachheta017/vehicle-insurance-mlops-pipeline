
# Vehicle Insurance Data Pipeline (End-to-End MLOps)

## At a glance

**Problem:** only 12% of 381,000 insurance customers are interested in vehicle insurance.
Who should the sales team call?

**Result:** calling the top 28% of the model's ranking reaches 76% of the interested
customers (offline test, ROC AUC 0.858).

**What makes it honest:** the first version reported F1 above 0.9. That came from
resampling the test data. [Found, fixed and reproducible](docs/model-comparison.md).

| Read | For |
|---|---|
| [Model card](docs/model-card.md) | cost of a call, SHAP explanations, who the model misses |
| [System design](docs/system-design.md) | batch or real time, latency, scaling, releases, monitoring |
| [A/B test plan](docs/ab-test-plan.md) | how to prove that calls made this way sell more |
| [Deployment screenshots](docs/deployment/) | the AWS deployment that ran before the resources were switched off |

---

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
   * `POST /predict` (JSON) returns the probability, the decision and the model version
   * `GET /ready` confirms the model is loaded; `GET /health` that the process is up

Training is not part of the web app. Run `python -m src.pipeline.training_pipeline`.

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

Offline estimates on 95,278 untouched test rows. `Response = 1` means the customer
said they are interested, not that they bought.

| ROC AUC | Average precision | Recall | Precision | F1 |
|---|---|---|---|---|
| 0.858 | 0.369 | 0.762 | 0.329 | 0.459 |

At the same call budget (28% of customers) the model finds about 75% of interested
customers, against 57% for a simple rule. Its top 10% are 3.25 times more likely to be
interested than average.

**Limitations:** results differ strongly by age (very few customers aged 25 or under, or
over 65, are contacted); the model predicts interest, not whether a call changes it; the
data is one static snapshot.

Comparisons, design reasons, group results and why earlier scores above 0.9 were wrong:
[docs/model-comparison.md](docs/model-comparison.md). Data analysis:
[notebook/exp-notebook-2.0.ipynb](notebook/exp-notebook-2.0.ipynb).

To rank a list of customers with a trained model:

```bash
python scripts/score_customers.py customers.csv path/to/model.pkl > ranked.csv
```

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

This configuration is for `demo.py` and prediction through the
cloud-backed model store. For local training/evaluation without cloud access,
use the previous section instead.

### 3) Push / verify data in MongoDB (one-time)

Use the notebooks inside `notebook/` to upload the dataset to MongoDB Atlas.

### 4) Run training pipeline

```bash
python demo.py
```

Artifacts will be generated under `artifact/`.

### Run the app without AWS

```bash
python scripts/evaluate_local.py notebook/data.csv --save artifact/local_model.pkl
# Windows PowerShell
$env:LOCAL_MODEL_PATH="artifact/local_model.pkl"; python app.py
# macOS/Linux
LOCAL_MODEL_PATH=artifact/local_model.pkl python app.py
```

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

* `tests.yaml` runs the tests on every push and pull request, with no cloud access.
* `aws.yaml` is started by hand while the AWS resources are switched off. It runs the
  tests, builds an image tagged with the commit SHA, pushes it to **ECR**, replaces the
  container on **EC2**, and rolls back to the previous image if `/ready` fails.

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

   * Actions tab → **Deploy to EC2** → **Run workflow**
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
pip install -r requirements-dev.txt
python -m unittest discover tests
```

---

## 🛣️ Roadmap

* Schedule the drift report and add dashboards and alarms
* Add **experiment tracking** (e.g., MLflow)
* Add **data/versioning** (e.g., DVC) and reproducible dataset snapshots
* Add **structured model registry** versioning in S3 (tags/metadata)

---

## 🙏 Acknowledgements

Project structure and learning flow are inspired by Vikash Das’ YouTube MLOps series and reference implementation.

* Reference repo: `vikashishere/YT-MLops-Proj1`
* Playlist: “The Ultimate MLOPS Course”

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
