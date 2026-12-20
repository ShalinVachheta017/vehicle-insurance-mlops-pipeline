"""
Performs model evaluation for the Vehicle Insurance Data Pipeline MLops project.
"""
from src.entity.config_entity import ModelEvaluationConfig
from src.entity.artifact_entity import ModelTrainerArtifact, DataIngestionArtifact, ModelEvaluationArtifact
from sklearn.metrics import average_precision_score
from src.exception import MyException
from src.constants import RANDOM_STATE, TARGET_COLUMN
from src.logger import logging
from src.utils.main_utils import load_object
from src.features import encode_features
import sys
import numpy as np
import pandas as pd
from typing import Optional
from src.entity.s3_estimator import Proj1Estimator
from dataclasses import dataclass

@dataclass
class EvaluateModelResponse:
    trained_model_score: float
    best_model_score: Optional[float]
    is_model_accepted: bool
    difference: float
    lowest_likely_gain: Optional[float] = None


def lowest_likely_gain(y, new, current, rounds: int = 200) -> float:
    """Low end of the 95% range of the gain in average precision.

    Both models are scored on the same resampled customers, so luck in the test set
    affects both and mostly cancels out.
    """
    y, new, current = np.asarray(y), np.asarray(new), np.asarray(current)
    rng = np.random.default_rng(RANDOM_STATE)
    gains = []
    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        gains.append(average_precision_score(y[rows], new[rows]) - average_precision_score(y[rows], current[rows]))
    return float(np.percentile(gains, 2.5))


class ModelEvaluation:

    def __init__(self, model_eval_config: ModelEvaluationConfig, data_ingestion_artifact: DataIngestionArtifact,
                 model_trainer_artifact: ModelTrainerArtifact):
        try:
            self.model_eval_config = model_eval_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.model_trainer_artifact = model_trainer_artifact
        except Exception as e:
            raise MyException(e, sys) from e

    def get_best_model(self) -> Optional[Proj1Estimator]:
        """
        Method Name :   get_best_model
        Description :   This function is used to get model from production stage.
        
        Output      :   Returns model object if available in s3 storage
        On Failure  :   Write an exception log and then raise an exception
        """
        try:
            bucket_name = self.model_eval_config.bucket_name
            model_path=self.model_eval_config.s3_model_key_path
            proj1_estimator = Proj1Estimator(bucket_name=bucket_name,
                                               model_path=model_path)

            if proj1_estimator.is_model_present(model_path=model_path):
                return proj1_estimator
            return None
        except Exception as e:
            raise  MyException(e,sys)
        
    def evaluate_model(self) -> EvaluateModelResponse:
        """
        Method Name :   evaluate_model
        Description :   This function is used to evaluate trained model 
                        with production model and choose best model 
        
        Output      :   Returns bool value based on validation results
        On Failure  :   Write an exception log and then raise an exception
        """
        try:
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            x, y = test_df.drop(TARGET_COLUMN, axis=1), test_df[TARGET_COLUMN]

            logging.info("Test data loaded and now transforming it for prediction...")

            x = encode_features(x)

            # Both models are scored here, by the same code, on the same test rows.
            trained_model = load_object(file_path=self.model_trainer_artifact.trained_model_file_path)
            new_scores = trained_model.predict_proba(x)
            trained_model_score = average_precision_score(y, new_scores)

            # A failure to look up, load or run the production model raises:
            # only a confirmed missing object counts as a first deployment.
            best_model = self.get_best_model()
            if best_model is None:
                best_model_score = gain = None
                difference = trained_model_score
                is_model_accepted = True
            else:
                current_scores = best_model.predict_proba(x)
                best_model_score = average_precision_score(y, current_scores)
                difference = trained_model_score - best_model_score
                gain = lowest_likely_gain(y, new_scores, current_scores)
                is_model_accepted = gain > self.model_eval_config.minimum_gain

            result = EvaluateModelResponse(trained_model_score=trained_model_score,
                                           best_model_score=best_model_score,
                                           is_model_accepted=is_model_accepted,
                                           difference=difference,
                                           lowest_likely_gain=gain
                                           )
            logging.info(f"Result: {result}")
            return result

        except Exception as e:
            raise MyException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        """
        Method Name :   initiate_model_evaluation
        Description :   This function is used to initiate all steps of the model evaluation
        
        Output      :   Returns model evaluation artifact
        On Failure  :   Write an exception log and then raise an exception
        """  
        try:
            print("------------------------------------------------------------------------------------------------")
            logging.info("Initialized Model Evaluation Component.")
            evaluate_model_response = self.evaluate_model()
            s3_model_path = self.model_eval_config.s3_model_key_path

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=evaluate_model_response.is_model_accepted,
                s3_model_path=s3_model_path,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
                changed_accuracy=evaluate_model_response.difference)

            logging.info(f"Model evaluation artifact: {model_evaluation_artifact}")
            return model_evaluation_artifact
        except Exception as e:
            raise MyException(e, sys) from e