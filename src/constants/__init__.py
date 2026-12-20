"""
Initializes the constants package for the Vehicle Insurance Data Pipeline MLOps project.

This file centralizes all project-wide constants + environment-driven config
(MongoDB, AWS, app host/port, artifact paths, etc.).
"""

# src/constants/__init__.py

import os
from datetime import date
from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# 1) Load environment variables
# -----------------------------------------------------------------------------
# Reads key=value pairs from a local ".env" file (if present) and merges them
# into the process environment. In Docker/EC2, env vars can also come from
# `docker run -e ...` or GitHub Actions.
load_dotenv()

# -----------------------------------------------------------------------------
# 2) Database (MongoDB) constants
# -----------------------------------------------------------------------------
# MongoDB DB + collection names used throughout ingestion/training/prediction.
DATABASE_NAME = "Vehicle-Insurance"
COLLECTION_NAME = "Vehicle-Insurance-Data"

# IMPORTANT:
# MONGODB_URL_KEY is the ENV VAR NAME (a string), not the value.
# MONGODB_URL is the actual connection string value read from the environment.
MONGODB_URL_KEY = "MONGODB_URL"  # The environment variable name (string)
MONGODB_URL = os.getenv(MONGODB_URL_KEY, "")  # The actual value

# -----------------------------------------------------------------------------
# 3) Artifact / pipeline constants
# -----------------------------------------------------------------------------
PIPELINE_NAME: str = ""                 # optional pipeline name if you use one
ARTIFACT_DIR: str = "artifact"          # root folder where pipeline artifacts are stored

MODEL_FILE_NAME = "model.pkl"           # final trained model filename
TARGET_COLUMN = "Response"              # target label column in dataset
CURRENT_YEAR = date.today().year

PREPROCSSING_OBJECT_FILE_NAME = "preprocessing.pkl"  # saved preprocessing pipeline

FILE_NAME: str = "data.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
SCHEMA_FILE_PATH = os.path.join("config", "schema.yaml")
# -----------------------------------------------------------------------------
# 4) AWS credentials (IMPORTANT: keep *_ENV_KEY as the ENV VAR NAME, not value)
# -----------------------------------------------------------------------------

# These are the environment variable NAMES (keys)
AWS_ACCESS_KEY_ID_ENV_KEY = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY_ENV_KEY = "AWS_SECRET_ACCESS_KEY"
AWS_DEFAULT_REGION_ENV_KEY = "AWS_DEFAULT_REGION"

# These are the actual values read from environment at runtime
AWS_ACCESS_KEY_ID = os.getenv(AWS_ACCESS_KEY_ID_ENV_KEY, "")
AWS_SECRET_ACCESS_KEY = os.getenv(AWS_SECRET_ACCESS_KEY_ENV_KEY, "")
AWS_DEFAULT_REGION = os.getenv(AWS_DEFAULT_REGION_ENV_KEY, "us-east-1")

# Backward compatible aliases (if your old code uses REGION_NAME)
REGION_NAME = AWS_DEFAULT_REGION


# -----------------------------------------------------------------------------
# 5) Data ingestion constants
# -----------------------------------------------------------------------------
# Data Ingestion related constant start with DATA_INGESTION VAR NAME
DATA_INGESTION_COLLECTION_NAME: str = "Vehicle-Insurance-Data"
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.25
RANDOM_STATE: int = 42

# -----------------------------------------------------------------------------
# 6) Data validation constants
# -----------------------------------------------------------------------------
# Data Validation related constant start with DATA_VALIDATION VAR NAME
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_FILE_NAME: str = "report.yaml"

# -----------------------------------------------------------------------------
# 7) Data transformation constants
# -----------------------------------------------------------------------------
# Data Transformation related constant start with DATA_TRANSFORMATION VAR NAME
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"

# -----------------------------------------------------------------------------
# 8) Model trainer constants
# -----------------------------------------------------------------------------
# MODEL TRAINER related constant start with MODEL_TRAINER var name
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME: str = "model.pkl"
MODEL_TRAINER_EXPECTED_F1_SCORE: float = 0.35  # predicting "Yes" for everyone scores about 0.22

# HistGradientBoostingClassifier settings, chosen by 5-fold cross-validation on the
# training split. Small learning rate, large leaves and L2 are the regularization.
MODEL_TRAINER_PARAMS: dict = {
    "learning_rate": 0.03,
    "max_iter": 400,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
}

# -----------------------------------------------------------------------------
# 9) Model evaluation + model registry constants
# -----------------------------------------------------------------------------
# A new model must beat the current one in average precision (how well it sorts customers)
# by more than this, even at the low end of the 95% range.
MODEL_EVALUATION_MINIMUM_GAIN: float = 0.0

# S3 bucket + key where you push/load models (model registry)
# S3 bucket names are global: set MODEL_BUCKET_NAME if this one is taken.
MODEL_BUCKET_NAME = os.getenv("MODEL_BUCKET_NAME") or "vehicle-insurance-model-registry"
MODEL_PUSHER_S3_KEY = "model-registry"

# -----------------------------------------------------------------------------
# 10) App constants (host/port)
# -----------------------------------------------------------------------------
# Keep these as defaults, but ALSO allow override from env so Docker/EC2 can control it.
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "5000"))
