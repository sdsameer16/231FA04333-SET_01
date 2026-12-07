import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.preprocessing import FEATURE_COLUMNS
from src.training import DEFAULT_MODEL_PATH


app = FastAPI(title="Used Car Price Prediction API")
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


class Vehicle(BaseModel):
    vehicle_age_years: int = Field(ge=0)
    kilometers_driven: int = Field(ge=0)
    engine_cc: int = Field(gt=0)
    owner_type: str
    fuel_type: str
    transmission: str
    service_history: str


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run the training/evaluation step first."
        )
    return joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "Used Car Price Prediction API"}


@app.post("/predict")
def predict(vehicle: Vehicle):
    features = pd.DataFrame([vehicle.model_dump()], columns=FEATURE_COLUMNS)
    prediction = load_model().predict(features)
    return {"predicted_price_band": str(prediction[0])}
