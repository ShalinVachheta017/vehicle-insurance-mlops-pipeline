"""
Handles prediction pipeline logic for the Vehicle Insurance Data Pipeline MLops project.
"""
from functools import lru_cache

from pandas import DataFrame

from src.entity.config_entity import VehiclePredictorConfig
from src.entity.s3_estimator import Proj1Estimator


@lru_cache(maxsize=1)
def get_estimator() -> Proj1Estimator:
    """One estimator per process, so the model is downloaded from S3 only once.

    It loads on the first prediction. Call get_estimator.cache_clear() after a
    new model is pushed.
    """
    config = VehiclePredictorConfig()
    return Proj1Estimator(bucket_name=config.model_bucket_name, model_path=config.model_file_path)


def predict(dataframe: DataFrame):
    return get_estimator().predict(dataframe)


def predict_proba(dataframe: DataFrame):
    return get_estimator().predict_proba(dataframe)
