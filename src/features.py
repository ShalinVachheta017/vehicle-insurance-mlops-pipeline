"""
The one place that turns raw customer records into model inputs.

Training, model evaluation, the local scripts and the web app all use it.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer

# Column order is part of the saved-model contract: earlier models expect all eleven.
FEATURES = [
    "Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured",
    "Annual_Premium", "Policy_Sales_Channel", "Vintage",
    "Vehicle_Age_lt_1_Year", "Vehicle_Age_gt_2_Years", "Vehicle_Damage_Yes",
]
# Removing these changed cross-validated ROC AUC by 0.0002 (notebook/exp-notebook-2.0.ipynb).
UNUSED_BY_MODEL = ["Gender", "Vintage", "Driving_License"]
MODEL_FEATURES = [name for name in FEATURES if name not in UNUSED_BY_MODEL]


def encode_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Encode raw columns. Extra columns such as id are ignored."""
    encoded = raw.assign(
        Gender=raw["Gender"].map({"Female": 0, "Male": 1}).astype(int),
        Vehicle_Age_lt_1_Year=(raw["Vehicle_Age"] == "< 1 Year").astype(int),
        Vehicle_Age_gt_2_Years=(raw["Vehicle_Age"] == "> 2 Years").astype(int),
        Vehicle_Damage_Yes=(raw["Vehicle_Damage"] == "Yes").astype(int),
    )
    return encoded[FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Keeps the model's columns. Trees need no scaling."""
    return ColumnTransformer([("model_inputs", "passthrough", MODEL_FEATURES)], remainder="drop")
