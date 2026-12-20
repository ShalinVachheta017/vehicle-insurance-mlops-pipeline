"""Promotion rules. Run: python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.cloud_storage.aws_storage import SimpleStorageService
from src.components.model_evaluation import ModelEvaluation
from src.entity.config_entity import ModelEvaluationConfig
from src.entity.s3_estimator import Proj1Estimator

LABELS = [1] * 100 + [0] * 100
RECORD = {"Gender": "Male", "Age": 40, "Driving_License": 1, "Region_Code": 28, "Previously_Insured": 0,
          "Annual_Premium": 30000, "Policy_Sales_Channel": 26, "Vintage": 100,
          "Vehicle_Age": "1-2 Year", "Vehicle_Damage": "Yes"}


def model_finding(positives):
    """Fake model that ranks `positives` of the 100 responders first and cannot tell the rest apart."""
    return SimpleNamespace(predict_proba=lambda x: np.array([1.0] * positives + [0.0] * (200 - positives)))


class PromotionTest(unittest.TestCase):
    def evaluate(self, new, incumbent):
        with tempfile.TemporaryDirectory() as tmp:
            test_csv = Path(tmp) / "test.csv"
            pd.DataFrame([RECORD] * 200).assign(Response=LABELS).to_csv(test_csv, index=False)
            evaluation = ModelEvaluation(
                ModelEvaluationConfig(),
                SimpleNamespace(test_file_path=test_csv),
                SimpleNamespace(trained_model_file_path="unused"),
            )
            with patch("src.components.model_evaluation.load_object", return_value=new), \
                    patch.object(evaluation, "get_best_model", return_value=incumbent):
                return evaluation.evaluate_model()

    def test_first_deployment_is_accepted(self):
        self.assertTrue(self.evaluate(model_finding(50), None).is_model_accepted)

    def test_clear_improvement_is_accepted(self):
        self.assertTrue(self.evaluate(model_finding(50), model_finding(40)).is_model_accepted)

    def test_gain_that_may_be_luck_is_rejected(self):
        self.assertFalse(self.evaluate(model_finding(50), model_finding(49)).is_model_accepted)

    def test_broken_incumbent_stops_promotion(self):
        broken = SimpleNamespace(predict_proba=MagicMock(side_effect=RuntimeError("cannot predict")))
        with self.assertRaisesRegex(Exception, "cannot predict"):
            self.evaluate(model_finding(50), broken)

    def test_s3_lookup_error_is_not_a_missing_model(self):
        estimator = Proj1Estimator.__new__(Proj1Estimator)
        estimator.bucket_name = "bucket"
        estimator.s3 = MagicMock()
        estimator.s3.s3_key_path_available.side_effect = RuntimeError("access denied")
        with self.assertRaisesRegex(RuntimeError, "access denied"):
            estimator.is_model_present("model.pkl")

    def test_only_the_exact_key_counts(self):
        storage = SimpleStorageService.__new__(SimpleStorageService)
        bucket = MagicMock()
        bucket.objects.filter.return_value = [SimpleNamespace(key="model.pkl.bak")]
        storage.get_bucket = lambda name: bucket
        self.assertFalse(storage.s3_key_path_available("bucket", "model.pkl"))


if __name__ == "__main__":
    unittest.main()
