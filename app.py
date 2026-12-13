"""
Main application entry point for the Vehicle Insurance Data Pipeline MLops project.
Handles orchestration of the pipeline and serves as the primary script to run the project.
"""

import os
import secrets
import subprocess
import sys
import threading
import traceback

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pandas import DataFrame
from pydantic import BaseModel, ConfigDict, Field, model_validator
from uvicorn import run as app_run

from src.pipeline.prediction_pipeline import get_estimator, predict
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
# Health check
# -----------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# -----------------------------
# Form parser
# -----------------------------
class DataForm(BaseModel):
    """
    Validated prediction input. Field order is the model's feature order.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    Gender: int = Field(ge=0, le=1)
    Age: int = Field(ge=18, le=100)
    Driving_License: int = Field(ge=0, le=1)
    Region_Code: float = Field(ge=0, le=100)
    Previously_Insured: int = Field(ge=0, le=1)
    Annual_Premium: float = Field(gt=0)
    Policy_Sales_Channel: float = Field(ge=0, le=500)
    Vintage: int = Field(ge=0)
    Vehicle_Age_lt_1_Year: int = Field(ge=0, le=1)
    Vehicle_Age_gt_2_Years: int = Field(ge=0, le=1)
    Vehicle_Damage_Yes: int = Field(ge=0, le=1)

    @model_validator(mode="after")
    def one_vehicle_age(self):
        if self.Vehicle_Age_lt_1_Year and self.Vehicle_Age_gt_2_Years:
            raise ValueError("Vehicle age cannot be both under 1 year and over 2 years")
        return self


# -----------------------------
# Routes
# -----------------------------
@app.get("/", tags=["authentication"])
async def index(request: Request):
    """
    Renders the main HTML form page.
    """
    return templates.TemplateResponse(request, "index.html", {"context": "Rendering"})


_training_lock = threading.Lock()


@app.post("/train")
def train(request: Request):
    """
    Run the training pipeline. Disabled unless TRAIN_TOKEN is set.

    A plain `def` runs in a worker thread, so predictions keep being served.
    """
    token = os.getenv("TRAIN_TOKEN")
    if not token:
        return JSONResponse({"status": False, "error": "Training is disabled"}, status_code=404)
    if not secrets.compare_digest(request.headers.get("X-Train-Token", "").encode(), token.encode()):
        return JSONResponse({"status": False, "error": "Invalid training token"}, status_code=401)
    if not _training_lock.acquire(blocking=False):
        return JSONResponse({"status": False, "error": "Training is already running"}, status_code=409)
    try:
        # A separate process gives each run its own artifact folder and memory.
        subprocess.run([sys.executable, "-m", "src.pipeline.training_pipeline"], cwd=BASE_DIR, check=True)
        get_estimator.cache_clear()
        return Response("Training successful!!!")
    except subprocess.CalledProcessError:
        return JSONResponse({"status": False, "error": "Training failed, see server logs"}, status_code=500)
    finally:
        _training_lock.release()


@app.post("/")
async def predictRouteClient(request: Request):
    """
    Receive form data and return prediction on same page.
    """
    try:
        form = DataForm(**await request.form())
    except ValueError:
        return JSONResponse({"status": False, "error": "Invalid prediction form data"}, status_code=422)

    try:
        value = predict(DataFrame([form.model_dump()]))[0]

        status = "Response-Yes" if int(value) == 1 else "Response-No"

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
