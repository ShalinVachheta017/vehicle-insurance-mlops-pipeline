import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

import app as service
from src.components.data_ingestion import in_test_set
from src.components.data_validation import DataValidation
from src.features import FEATURES, MODEL_FEATURES, build_preprocessor, encode_features

FORM = {"Gender": "Male", "Age": 40, "Driving_License": 1, "Region_Code": 28, "Previously_Insured": 0,
        "Annual_Premium": 30000, "Policy_Sales_Channel": 26, "Vintage": 100,
        "Vehicle_Age": "1-2 Year", "Vehicle_Damage": "Yes"}


class ServingTest(unittest.TestCase):
    client = TestClient(service.app)

    def test_form_is_encoded_in_saved_model_column_order(self):
        with patch.object(service, "predict", return_value=[1]) as predict, \
                patch.object(service, "predict_proba", return_value=[0.42]), \
                patch.object(service, "model_version", return_value="v1"):
            response = self.client.post("/", data=FORM)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Response-Yes (probability of interest 42%)", response.text)
        sent = predict.call_args.args[0]
        self.assertEqual(list(sent.columns), FEATURES)
        self.assertEqual(sent.iloc[0][["Gender", "Vehicle_Damage_Yes", "Vehicle_Age_lt_1_Year"]].tolist(), [1, 1, 0])

    def test_web_app_and_training_encode_a_row_the_same_way(self):
        rows = pd.read_csv("notebook/data.csv", nrows=20)
        for _, row in rows.iterrows():
            record = service.DataForm(**row[list(FORM)].to_dict())
            served = encode_features(pd.DataFrame([record.model_dump()]))
            trained = encode_features(row.to_frame().T)
            self.assertEqual(served.astype(float).values.tolist(), trained.astype(float).values.tolist())

    def test_new_model_ignores_unused_columns(self):
        rows = encode_features(pd.read_csv("notebook/data.csv", nrows=5))
        self.assertEqual(build_preprocessor().fit_transform(rows).shape, (5, len(MODEL_FEATURES)))
        self.assertNotIn("Gender", MODEL_FEATURES)

    def test_home_page_renders(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("Result:", page.text)

    def test_bad_input_is_422(self):
        for bad in ({"Age": "x"}, {"Age": 5}, {"Gender": "?"}, {"Annual_Premium": "nan"},
                    {"Vehicle_Age": "old"}):
            with self.subTest(bad):
                self.assertEqual(self.client.post("/", data={**FORM, **bad}).status_code, 422)

    def test_json_api(self):
        with patch.object(service, "predict", return_value=[0]), \
                patch.object(service, "predict_proba", return_value=[0.1]), \
                patch.object(service, "model_version", return_value="v1"):
            body = self.client.post("/predict", json=FORM).json()
            self.assertEqual(body["interested"], False)
            self.assertEqual((body["probability"], body["model_version"]), (0.1, "v1"))
            self.assertEqual(self.client.post("/predict", json={**FORM, "Age": 3}).status_code, 422)

    def test_ready_fails_when_model_cannot_load(self):
        with patch.object(service, "model_version", side_effect=RuntimeError("no model")):
            self.assertEqual(self.client.get("/ready").status_code, 503)

    def test_training_is_not_exposed_by_the_web_app(self):
        self.assertIn(self.client.post("/train").status_code, (404, 405))


class LoginTest(unittest.TestCase):
    def test_password_protects_everything_but_health(self):
        client = TestClient(service.app)
        with patch.dict("os.environ", {"APP_PASSWORD": "secret-1"}):
            self.assertEqual(client.get("/").status_code, 401)
            self.assertEqual(client.post("/predict", json=FORM).status_code, 401)
            self.assertEqual(client.post("/", data=FORM, auth=("agent", "wrong")).status_code, 401)
            self.assertEqual(client.get("/", auth=("agent", "secret-1")).status_code, 200)
            self.assertEqual(client.get("/health").status_code, 200)


class SplitTest(unittest.TestCase):
    def test_customers_keep_their_side_when_data_grows(self):
        data = pd.read_csv("notebook/data.csv", nrows=20000)
        before = in_test_set(data.head(5000), 0.25)
        shuffled = data.sample(frac=1, random_state=1).astype({"Age": float})
        after = in_test_set(shuffled, 0.25).sort_index()
        self.assertTrue((before == after.head(5000)).all())
        self.assertAlmostEqual(after.mean(), 0.25, delta=0.02)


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
