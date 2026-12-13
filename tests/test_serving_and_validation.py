import os
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

import app as service
from src.components.data_validation import DataValidation
from src.features import FEATURES, MODEL_FEATURES, build_preprocessor, encode_features

FORM = {"Gender": "Male", "Age": 40, "Driving_License": 1, "Region_Code": 28, "Previously_Insured": 0,
        "Annual_Premium": 30000, "Policy_Sales_Channel": 26, "Vintage": 100,
        "Vehicle_Age": "1-2 Year", "Vehicle_Damage": "Yes"}


class ServingTest(unittest.TestCase):
    client = TestClient(service.app)

    def test_form_is_encoded_in_saved_model_column_order(self):
        with patch.object(service, "predict", return_value=[1]) as predict, \
                patch.object(service, "predict_proba", return_value=[0.42]):
            response = self.client.post("/", data=FORM)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Response-Yes (probability of interest 42%)", response.text)
        sent = predict.call_args.args[0]
        self.assertEqual(list(sent.columns), FEATURES)
        self.assertEqual(sent.iloc[0][["Gender", "Vehicle_Damage_Yes", "Vehicle_Age_lt_1_Year"]].tolist(), [1, 1, 0])

    def test_new_model_ignores_unused_columns(self):
        rows = encode_features(pd.read_csv("notebook/data.csv", nrows=5))
        self.assertEqual(build_preprocessor().fit_transform(rows).shape, (5, len(MODEL_FEATURES)))
        self.assertNotIn("Gender", MODEL_FEATURES)

    def test_home_page_renders(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_bad_input_is_422(self):
        for bad in ({"Age": "x"}, {"Age": 5}, {"Gender": "?"}, {"Annual_Premium": "nan"},
                    {"Vehicle_Age": "old"}):
            with self.subTest(bad):
                self.assertEqual(self.client.post("/", data={**FORM, **bad}).status_code, 422)

    def test_training_is_off_without_token_and_checks_it(self):
        with patch.object(service.subprocess, "run") as run:
            with patch.dict(os.environ, {"TRAIN_TOKEN": ""}):
                self.assertEqual(self.client.post("/train").status_code, 404)
            with patch.dict(os.environ, {"TRAIN_TOKEN": "secret"}):
                self.assertEqual(self.client.post("/train", headers={"X-Train-Token": "no"}).status_code, 401)
                run.assert_not_called()
                self.assertEqual(self.client.post("/train", headers={"X-Train-Token": "secret"}).status_code, 200)
        run.assert_called_once()


class ValidationTest(unittest.TestCase):
    def test_reports_nulls_unknown_categories_and_ranges(self):
        validation = DataValidation(None, None)
        good = pd.read_csv("notebook/data.csv", nrows=1000)
        self.assertEqual(validation.find_invalid_values(good), [])
        bad = good.astype({"Age": float})
        bad.loc[0, "Gender"] = "?"
        bad.loc[1, "Age"] = None
        bad.loc[2, "Annual_Premium"] = -1
        self.assertEqual(len(validation.find_invalid_values(bad)), 3)


if __name__ == "__main__":
    unittest.main()
