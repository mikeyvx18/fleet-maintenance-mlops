import os
import sys
from pathlib import Path


os.environ["FLEET_API_KEY"] = "test-only-fleet-key"

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))


from fleet.api import app

from fastapi.testclient import TestClient

client = TestClient(app)

SAMPLE_RECORD = {
    "odometer_km": 176000.0,
    "km_today": 95.0,
    "engine_hours_today": 8.5,
    "idle_min": 45.0,
    "avg_speed_kmh": 42.0,
    "harsh_brake_count": 2,
    "harsh_accel_count": 1,
    "max_engine_temp_c": 98.0,
    "min_oil_pressure_kpa": 210.0,
    "min_battery_v": 12.2,
    "min_tire_pressure_kpa": 230.0,
    "fuel_l_per_100km": 18.5,
    "active_fault_codes": 1,
    "cargo_load_pct": 65.0,
    "ambient_temp_c": 22.0,
    "service_age_days": 75.0,
}

HEADERS = {"X-API-Key": "test-only-fleet-key"}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_requires_api_key():
    response = client.post("/predict", json=SAMPLE_RECORD)
    assert response.status_code == 401


def test_single_prediction():
    response = client.post("/predict", json=SAMPLE_RECORD, headers=HEADERS)
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] in [0, 1]
    assert 0 <= result["unplanned_repair_probability"] <= 1
    assert result["prediction_horizon_days"] == 14


def test_batch_prediction():
    response = client.post(
        "/predict/batch",
        json={"records": [SAMPLE_RECORD, SAMPLE_RECORD]},
        headers=HEADERS,
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["predictions"]) == 2


def test_missing_values_are_supported():
    record = SAMPLE_RECORD.copy()
    record["min_oil_pressure_kpa"] = None
    record["km_today"] = None
    response = client.post("/predict", json=record, headers=HEADERS)
    assert response.status_code == 200


def test_negative_count_is_rejected():
    record = SAMPLE_RECORD.copy()
    record["harsh_brake_count"] = -1
    response = client.post("/predict", json=record, headers=HEADERS)
    assert response.status_code == 422


def test_unknown_feature_is_rejected():
    record = SAMPLE_RECORD.copy()
    record["driver_name"] = "Example"
    response = client.post("/predict", json=record, headers=HEADERS)
    assert response.status_code == 422


def test_batch_size_limit():
    response = client.post(
        "/predict/batch",
        json={"records": [SAMPLE_RECORD] * 501},
        headers=HEADERS,
    )
    assert response.status_code == 422
