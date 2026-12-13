"""
Handles prediction pipeline logic for the Vehicle Insurance Data Pipeline MLops project.
"""
import os
from functools import lru_cache

from pandas import DataFrame

from src.entity.config_entity import VehiclePredictorConfig
from src.entity.s3_estimator import Proj1Estimator
from src.utils.main_utils import load_object


@lru_cache(maxsize=1)
def get_estimator():
    """One estimator per process, so the model is downloaded from S3 only once.

    It loads on first use. Restart the app to pick up a new model.

    Set LOCAL_MODEL_PATH to serve a model file from disk without AWS.
    """
    local_path = os.getenv("LOCAL_MODEL_PATH")
    if local_path:
        # Loading a pickle runs code: only point this at a model you produced.
        return load_object(local_path)
    config = VehiclePredictorConfig()
    return Proj1Estimator(bucket_name=config.model_bucket_name, model_path=config.model_file_path)


def model_version() -> str:
    """Loads the model if needed. Models saved before versions existed say "unknown"."""
    model = get_estimator()
    if isinstance(model, Proj1Estimator):
        if model.loaded_model is None:
            model.loaded_model = model.load_model()
        model = model.loaded_model
    return getattr(model, "version", "unknown")


def predict(dataframe: DataFrame):
    return get_estimator().predict(dataframe)


def predict_proba(dataframe: DataFrame):
    return get_estimator().predict_proba(dataframe)
