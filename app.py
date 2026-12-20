"""
Main application entry point for the Vehicle Insurance Data Pipeline MLops project.
Handles orchestration of the pipeline and serves as the primary script to run the project.
"""

import json
import logging
import os
import secrets
import traceback
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pandas import DataFrame
from pydantic import BaseModel, ConfigDict, Field
from uvicorn import run as app_run

from src.features import encode_features
from src.pipeline.prediction_pipeline import model_version, predict, predict_proba
from src.request_logging import RequestLoggingMiddleware

# -----------------------------
# App + Config
# -----------------------------
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "5000"))

app = FastAPI()

# Docker-safe base directory (this file's folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Static + Templates (absolute paths => stable in Docker)
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR, "static")),
    name="static",
)
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# No CORS middleware: the form is served from this origin, and browsers block
# other origins by default.
app.add_middleware(RequestLoggingMiddleware)

# -----------------------------
# Login
# -----------------------------
def login(credentials: HTTPBasicCredentials | None = Depends(HTTPBasic(auto_error=False))):
    """Ask for a password (plain ASCII) when APP_PASSWORD is set. Use HTTPS, or it travels unprotected."""
    password = os.getenv("APP_PASSWORD")
    if not password:
        return  # local use
    user = os.getenv("APP_USER", "agent")
    given = credentials or HTTPBasicCredentials(username="", password="")
    user_ok = secrets.compare_digest(given.username.encode(), user.encode())
    password_ok = secrets.compare_digest(given.password.encode(), password.encode())
    if not (user_ok and password_ok):
        raise HTTPException(401, "Login needed", headers={"WWW-Authenticate": "Basic"})


# -----------------------------
# Health check
# -----------------------------
@app.get("/health")
def health():
    """The process is up."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """The model is loaded and can serve. Deployments check this one."""
    try:
        return {"status": "ok", "model_version": model_version()}
    except Exception:
        traceback.print_exc()
        return JSONResponse({"status": "model not loaded"}, status_code=503)


# -----------------------------
# Form parser
# -----------------------------
class DataForm(BaseModel):
    """
    Validated prediction input, in the same raw form as the training data.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    Gender: Literal["Female", "Male"]
    Age: int = Field(ge=18, le=100)
    Driving_License: int = Field(ge=0, le=1)
    Region_Code: float = Field(ge=0, le=100)
    Previously_Insured: int = Field(ge=0, le=1)
    Annual_Premium: float = Field(gt=0)
    Policy_Sales_Channel: float = Field(ge=0, le=500)
    Vintage: int = Field(ge=0)
    Vehicle_Age: Literal["< 1 Year", "1-2 Year", "> 2 Years"]
    Vehicle_Damage: Literal["Yes", "No"]


# -----------------------------
# Routes
# -----------------------------
@app.get("/", dependencies=[Depends(login)])
async def index(request: Request):
    """
    Renders the main HTML form page.
    """
    return templates.TemplateResponse(request, "index.html", {"context": None})


def score(record: DataForm, request: Request):
    """Predict one customer. Returns (interested, probability, model version)."""
    features = encode_features(DataFrame([record.model_dump()]))
    interested = bool(predict(features)[0])
    probability = float(predict_proba(features)[0])
    version = model_version()
    # Outputs only: request data is never logged.
    logging.getLogger("prediction").info(json.dumps({
        "event": "prediction", "request_id": request.state.request_id,
        "model_version": version, "interested": interested, "probability": round(probability, 4),
    }))
    return interested, probability, version


@app.post("/predict", dependencies=[Depends(login)])
def predict_json(record: DataForm, request: Request):
    """JSON in, JSON out. Invalid input gets a 422 from the DataForm schema."""
    try:
        interested, probability, version = score(record, request)
    except Exception:
        traceback.print_exc()
        return JSONResponse({"error": "Prediction failed"}, status_code=500)
    return {
        "interested": interested,
        "probability": probability,
        "model_version": version,
        "request_id": request.state.request_id,
    }


@app.post("/", dependencies=[Depends(login)])
async def predictRouteClient(request: Request):
    """
    Receive form data and return prediction on same page.
    """
    try:
        form = DataForm(**await request.form())
    except ValueError:
        return JSONResponse({"status": False, "error": "Invalid prediction form data"}, status_code=422)

    try:
        interested, probability, _ = score(form, request)

        label = "Response-Yes" if interested else "Response-No"
        status = f"{label} (probability of interest {probability:.0%})"

        return templates.TemplateResponse(request, "index.html", {"context": status})

    except Exception:
        # Full traceback in docker logs
        traceback.print_exc()
        return JSONResponse({"status": False, "error": "Prediction failed"}, status_code=500)


# -----------------------------
# Run app
# -----------------------------
if __name__ == "__main__":
    app_run(app, host=APP_HOST, port=APP_PORT)

"""
Use test dataset to see our model prediction result on web page is correct or not.

test dataset can be found in:
artifacts/data_ingestion/../test.csv
"""
