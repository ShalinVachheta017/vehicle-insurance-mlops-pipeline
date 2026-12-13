
# Vehicle Insurance Data Pipeline - MLOps Project

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](Dockerfile)

This document provides a comprehensive overview of the **Vehicle-Insurance-DataPipeline-MLops-** project, an end-to-end MLOps solution for building, deploying, and monitoring a model that predicts which customers are interested in vehicle insurance.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Architecture](#-architecture)
- [Prerequisites & Dependencies](#-prerequisites--dependencies)
- [Installation & Setup](#-installation--setup)
- [Project Structure](#-project-structure)
- [Pipeline Flow](#-pipeline-flow)
- [Stage-wise Pipeline Details](#-stage-wise-pipeline-details)
- [Code Structure](#-code-structure)
- [Usage](#-usage)
- [Testing](#-testing)
- [Deployment](#-deployment)
- [Monitoring & Logging](#-monitoring--logging)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Project Overview

### Purpose
A learning MLOps project that ranks health insurance customers by how likely they are to say they are interested in vehicle insurance, so a sales team can decide whom to call. It does not predict claims, set prices or assess risk.

### Key Features
- **Modular Pipeline**: Each stage is its own component.
- **Cloud Integration**: AWS S3 for the model file.
- **Data Validation**: Schema, null, category and range checks.
- **Safe Promotion**: A new model must beat the current one on the same test rows.
- **Monitoring**: JSON logs and a drift report.

### Technologies Used
- **Programming Language**: Python 3.10+
- **ML Framework**: Scikit-learn, Pandas, NumPy
- **Cloud Storage**: AWS S3
- **Database**: MongoDB
- **Containerization**: Docker
- **Version Control**: Git
- **CI/CD**: GitHub Actions (Automated Build & Deploy)
- **Web Framework**: FastAPI with Uvicorn
- **Deployment**: AWS EC2 with Docker

---

## 🏗️ Architecture

The project follows a layered architecture:

```
┌─────────────────┐
│   Application   │  (app.py, scripts/)
├─────────────────┤
│   Pipeline      │  (training_pipeline.py, prediction_pipeline.py)
├─────────────────┤
│   Components    │  (data_ingestion, validation, etc.)
├─────────────────┤
│   Services      │  (cloud_storage, data_access, etc.)
├─────────────────┤
│   Utilities     │  (logger, exception, utils)
├─────────────────┤
│   Configuration │  (config/, constants/)
└─────────────────┘
```

### Data Flow
1. Raw data → MongoDB
2. Ingestion → Validation → Transformation
3. Training → Evaluation → Deployment
4. Artifacts → S3 Storage

---

## 📦 Prerequisites & Dependencies

### System Requirements
- Python 3.10 or higher
- Docker (for containerized deployment)
- AWS CLI configured with appropriate permissions
- MongoDB instance (local or cloud)

### Python Dependencies
See `requirements.txt` for full list. Key packages:
- `pandas`, `numpy`, `scikit-learn`
- `boto3` (AWS SDK)
- `pymongo` (MongoDB driver)
- `pyyaml` (Configuration)

`imbalanced-learn` is not a project dependency. Only `scripts/reproduce_leakage.py`, which recreates the old leak, needs it.

---

## 🚀 Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone <repository-url>
   cd Vehicle-Insurance-DataPipeline-MLops-
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment**
   - Create a `.env` file (see `docs/setup.md`)
   - Set AWS credentials and MongoDB URI
   - Check `config/schema.yaml`

5. **Run Setup**
   ```bash
   python setup.py install
   ```

---

## 📁 Root Files

| File                    | Description                                                                 |
|-------------------------|-----------------------------------------------------------------------------|
| **app.py**              | FastAPI application entry point; serves prediction API on port 5000.        |
| **demo.py**             | Training pipeline entry point; runs full ML pipeline.                       |
| **Dockerfile**          | Docker image build instructions for containerized deployment.               |
| **requirements.txt**    | List of Python dependencies (scikit-learn==1.7.2, boto3, etc.).             |
| **pyproject.toml**      | Python packaging and dependency configuration.                              |
| **setup.py**            | Script for installing the project as a package.                             |
| **template.py**         | Template for creating new modules/scripts.                                  |
| **LICENSE**             | MIT License file.                                                           |
| **README.md**           | Main project documentation and usage instructions.                          |
| **crashcourse.txt**     | Learning notes and crash course summary.                                    |
| **project_flow.txt**    | Describes the project workflow.                                             |
| **workflow.txt**        | Workflow steps in text format.                                              |

---

## 📂 Key Folders

| Folder         | Description                                                                                  |
|----------------|----------------------------------------------------------------------------------------------|
| **src/**       | Main source code, organized into submodules (see below for details).                         |
| **config/**    | Configuration files (schema.yaml, business.yaml).                                               |
| **templates/** | HTML templates for FastAPI web interface.                                                    |
| **static/**    | Static CSS/JS files for web interface.                                                       |
| **.github/**   | GitHub Actions workflows (tests.yaml, aws.yaml).                                                  |
| **notebook/**  | Jupyter notebooks and data files for experimentation.                                        |
| **artifact/**  | *(Local only)* Output artifacts from pipeline runs, organized by timestamp.                  |
| **logs/**      | *(Local only)* Log files generated by the application.                                       |

---

## 📦 Source Code Structure (`src/`)

- **cloud_storage/**: Utilities for interacting with cloud storage (e.g., AWS S3).
- **components/**: Core pipeline components:
  - `data_ingestion.py`: Loads data from MongoDB to feature store.
  - `data_validation.py`: Validates data schema and integrity.
  - `data_transformation.py`: Transforms and preprocesses data.
  - `model_trainer.py`: Trains machine learning models.
  - `model_evaluation.py`: Evaluates trained models.
  - `model_pusher.py`: Pushes models to deployment targets.
- **configuration/**: Configuration management (e.g., MongoDB connection).
- **constants/**: Project-wide constants (e.g., file paths, column names).
- **data_access/**: Data access layer for reading/writing data.
- **entity/**: Entity definitions for configuration and artifacts.
- **exception/**: Custom exception classes.
- **logger/**: Logging utilities.
- **pipeline/**: Pipeline orchestration (training and prediction).
- **utils/**: Utility functions (e.g., file I/O, helpers).

---


## 🗺️ Pipeline Flow (Mermaid Diagram)

```mermaid
flowchart TD
    A[Start: app.py/demo.py] --> B[data_ingestion.py\n(Data Ingestion)]
    B --> C[data_validation.py\n(Data Validation)]
    C --> D[data_transformation.py\n(Data Transformation)]
    D --> E[model_trainer.py\n(Model Training)]
    E --> F[model_evaluation.py\n(Model Evaluation)]
    F --> G[model_pusher.py\n(Model Pushing)]
    G --> H[Artifacts Saved to S3]
    H --> I[End]
```

---


## 🔎 Stage-wise Pipeline Details

### 0. Configuration & Initialization
- **Purpose:** Sets up all configuration, constants, and logging for the pipeline.
- **Key Steps:**
  - Loads configuration files (YAML, TOML, etc.).
  - Sets up logging and exception handling.
  - Defines constants and environment variables.
- **Artifacts Produced:**
  - Configuration objects
  - Log files

### 1. Data Ingestion (`data_ingestion.py`)
- **Purpose:** Loads raw data from MongoDB (or other sources) and saves it to a feature store (CSV or DataFrame).
- **Key Steps:**
  - Connects to MongoDB using configuration.
  - Exports the specified collection as a DataFrame.
  - Saves the raw data to a local feature store directory.
  - Splits the data into train and test sets.
- **Artifacts Produced:**
  - Raw data file
  - Train and test data files
  - DataIngestionArtifact (metadata about the ingestion)
- **Technical Details:** Uses `Proj1Data` class for MongoDB interaction, supports configurable collection names.

### 2. Data Validation (`data_validation.py`)
- **Purpose:** Ensures the ingested data meets schema and quality requirements.
- **Key Steps:**
  - Loads the schema definition (from YAML).
  - Checks number and names of columns.
  - Validates data types and missing values.
  - Optionally, checks for data drift or anomalies.
- **Artifacts Produced:**
  - Validation report (JSON/YAML)
  - DataValidationArtifact (validation results and paths)
- **Technical Details:** Schema validation against predefined YAML config, raises exceptions on failure.

### 3. Data Transformation (`data_transformation.py`)
- **Purpose:** Prepares data for modeling by applying feature engineering and preprocessing.
- **Key Steps:**
  - Loads train and test data.
  - Applies transformations (e.g., scaling, encoding, imputation).
  - No resampling: class imbalance is handled by tuning the decision threshold.
  - Saves transformed arrays and transformation objects (e.g., pipeline, scaler).
- **Artifacts Produced:**
  - Transformed train and test arrays
  - Preprocessing pipeline object
  - DataTransformationArtifact (metadata and paths)
- **Technical Details:** Uses Scikit-learn pipelines for reproducibility, supports numerical and categorical features.

### 4. Model Training (`model_trainer.py`)
- **Purpose:** Trains a machine learning model using the transformed data.
- **Key Steps:**
  - Loads transformed data and pipeline.
  - Trains gradient boosting with a threshold tuned by cross-validation.
  - Evaluates on validation/test set (F1, precision, recall).
  - Saves the trained model and metrics.
- **Artifacts Produced:**
  - Trained model file
  - Training metrics report
  - ModelTrainerArtifact (model path, metrics)
- **Technical Details:** Configurable hyperparameters, supports multiple algorithms via estimator classes.

### 5. Model Evaluation (`model_evaluation.py`)
- **Purpose:** Compares the newly trained model with the best/production model.
- **Key Steps:**
  - Loads the new and best (previous) models.
  - Evaluates both on a holdout/test set.
  - Compares metrics (e.g., F1 score).
  - Decides if the new model should be promoted.
- **Artifacts Produced:**
  - Evaluation report (comparison)
  - ModelEvaluationArtifact (accept/reject decision)
- **Technical Details:** Uses S3Estimator for loading production models, threshold-based acceptance.

### 6. Model Pushing (`model_pusher.py`)
- **Purpose:** Deploys/promotes the accepted model to a production location (e.g., S3 bucket).
- **Key Steps:**
  - Uploads the model and related artifacts to cloud storage (S3).
  - Updates model registry or deployment pointer.
- **Artifacts Produced:**
  - ModelPusherArtifact (deployment metadata)
  - Model and pipeline objects in S3/production
- **Technical Details:** Integrates with SimpleStorageService for S3 operations, supports versioning.

### 7. Monitoring & Logging (Optional, via `logger/`, `logs/`)
- **Purpose:** Tracks pipeline execution, errors, and performance for debugging and auditing.
- **Key Steps:**
  - Logs each stage's start, end, and errors.
  - Stores logs in the `logs/` directory.
  - Optionally, sends alerts or metrics to monitoring tools.
- **Artifacts Produced:**
  - Log files
  - Monitoring reports (if implemented)

### 8. Artifact Management (via `artifact/`)
- **Purpose:** Stores all intermediate and final outputs for reproducibility and traceability.
- **Key Steps:**
  - Organizes artifacts by timestamp and stage.
  - Stores raw, processed, and model files.
  - Maintains metadata for each run.
- **Artifacts Produced:**
  - All pipeline artifacts (data, models, reports)

### 9. Utilities & Helpers (via `utils/`, `constants/`, etc.)
- **Purpose:** Provides reusable functions, constants, and helpers for all pipeline stages.
- **Key Steps:**
  - File I/O, YAML/JSON reading, saving/loading models.
  - Common error handling and utility functions.
- **Artifacts Produced:**
  - Utility modules
  - Helper scripts

---

## 🏗️ Code Structure Example

```plaintext
src/
├── cloud_storage/
│   └── aws_storage.py          # AWS S3 utilities
├── components/
│   ├── data_ingestion.py       # Data loading from MongoDB
│   ├── data_validation.py      # Schema and quality validation
│   ├── data_transformation.py  # Feature engineering
│   ├── model_trainer.py        # ML model training
│   ├── model_evaluation.py     # Model comparison
│   └── model_pusher.py         # Model deployment
├── configuration/
│   └── mongo_db_connection.py  # DB connection setup
├── constants/
│   └── __init__.py             # Project constants
├── data_access/
│   └── proj1_data.py           # Data access layer
├── entity/
│   ├── artifact_entity.py      # Artifact definitions
│   ├── config_entity.py        # Config entities
│   ├── estimator.py            # Model estimators
│   └── s3_estimator.py         # S3-based estimators
├── exception/
│   └── __init__.py             # Custom exceptions
├── logger/
│   └── __init__.py             # Logging setup
├── pipeline/
│   ├── training_pipeline.py    # Training orchestration
│   └── prediction_pipeline.py  # Prediction pipeline
├── utils/
│   └── main_utils.py           # Utility functions
└── features.py                 # One feature encoding for training and serving
```

---

## � Usage

### Running the Pipeline
```bash
# Run training pipeline
python demo.py

# Run FastAPI application (local)
python app.py
# Access at http://localhost:5000

# Check AWS access
python test_utilities/test_aws_connection.py
```

### API Usage
```python
from src.pipeline.training_pipeline import TrainPipeline

pipeline = TrainPipeline()
pipeline.run_pipeline()
```

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
python -m unittest discover tests
```

---

## 🚀 Deployment

### Docker
```bash
# Build Docker image
docker build -t vehicle-insurance-mlops .

# Run container locally
docker run -p 5000:5000 \
  -e MONGODB_URL="your-mongodb-url" \
  -e AWS_ACCESS_KEY_ID="your-key" \
  -e AWS_SECRET_ACCESS_KEY="your-secret" \
  -e AWS_DEFAULT_REGION="us-east-1" \
  vehicle-insurance-mlops
```

### AWS EC2 Deployment (CI/CD)
The `aws.yaml` workflow is started by hand while the AWS resources are switched off. It runs the tests, pushes an image tagged with the commit SHA to ECR, replaces the container on the EC2 runner and rolls back if `/ready` fails.

**Required GitHub Secrets:**
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_DEFAULT_REGION`
- `ECR_REPO`
- `MONGODB_URL`

---

## 📊 Monitoring & Logging

- Logs stored in `logs/` directory
- Structured logging with timestamps
- Error tracking and alerting (optional)

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and add tests
4. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*For more information, contact the development team or refer to the README.md.*