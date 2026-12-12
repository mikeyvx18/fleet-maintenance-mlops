import json
import os
from pathlib import Path
from typing import Annotated

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator


PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_DIR / "artifacts" / "reports" / "deployment_config.json"

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Deployment configuration not found: {CONFIG_PATH}"
    )

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    DEPLOYMENT_CONFIG = json.load(file)

MODEL_NAME = DEPLOYMENT_CONFIG["registered_model_name"]
MODEL_VERSION = DEPLOYMENT_CONFIG["model_version"]
DECISION_THRESHOLD = float(DEPLOYMENT_CONFIG["threshold"])
FEATURES = DEPLOYMENT_CONFIG["features"]
TRACKING_URI = (PROJECT_DIR / "mlruns").resolve().as_uri()

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

COUNT_FEATURES = {
    "harsh_brake_count",
    "harsh_accel_count",
    "active_fault_codes",
}

model = mlflow.sklearn.load_model(MODEL_URI)


app = FastAPI(
    title="Fleet Maintenance Prediction API",
    description=(
        "Predicts the risk of an unplanned repair within the next 14 days. "
        "This is a screening aid, not an autonomous maintenance decision."
    ),
    version="1.0.0",
)


class VehicleFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    odometer_km: float | None
    km_today: float | None
    engine_hours_today: float
    idle_min: float
    avg_speed_kmh: float
    harsh_brake_count: int = Field(ge=0)
    harsh_accel_count: int = Field(ge=0)
    max_engine_temp_c: float | None
    min_oil_pressure_kpa: float | None
    min_battery_v: float | None
    min_tire_pressure_kpa: float | None
    fuel_l_per_100km: float | None
    active_fault_codes: int = Field(ge=0)
    cargo_load_pct: float
    ambient_temp_c: float
    service_age_days: float | None

    @field_validator(
        "engine_hours_today",
        "idle_min",
        "avg_speed_kmh",
        "cargo_load_pct",
        "ambient_temp_c",
    )
    @classmethod
    def values_must_be_finite(cls, value):
        if not pd.notna(value) or abs(value) == float("inf"):
            raise ValueError("Value must be finite.")
        return value

    @field_validator(
        "odometer_km",
        "km_today",
        "max_engine_temp_c",
        "min_oil_pressure_kpa",
        "min_battery_v",
        "min_tire_pressure_kpa",
        "fuel_l_per_100km",
        "service_age_days",
    )
    @classmethod
    def optional_values_must_be_finite(cls, value):
        if value is not None:
            if not pd.notna(value) or abs(value) == float("inf"):
                raise ValueError("Value must be finite or null.")
        return value


class BatchPredictionRequest(BaseModel):
    records: list[VehicleFeatures] = Field(min_length=1, max_length=500)


def verify_api_key(
    x_api_key: Annotated[str | None, Header()] = None,
):
    expected_key = os.getenv("FLEET_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )

    if x_api_key is None or x_api_key != expected_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )


def predict_records(records: list[VehicleFeatures]):
    rows = [record.model_dump() for record in records]
    frame = pd.DataFrame(rows, columns=FEATURES)

    for column in COUNT_FEATURES:
        frame[column] = frame[column].astype("int64")

    for column in FEATURES:
        if column not in COUNT_FEATURES:
            frame[column] = frame[column].astype("float64")


    probabilities = model.predict_proba(frame)[:, 1]
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)

    return [
        {
            "prediction": int(prediction),
            "unplanned_repair_probability": round(float(probability), 6),
            "threshold": DECISION_THRESHOLD,
            "prediction_horizon_days": 14,
            "interpretation": (
                "Elevated risk; prioritize for maintenance review."
                if prediction == 1
                else "Below the configured alert threshold."
            ),
        }
        for prediction, probability in zip(predictions, probabilities)
    ]


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict(record: VehicleFeatures):
    return predict_records([record])[0]


@app.post("/predict/batch", dependencies=[Depends(verify_api_key)])
def predict_batch(request: BatchPredictionRequest):
    return {
        "count": len(request.records),
        "predictions": predict_records(request.records),
    }
