import pandas as pd
import pytest
from fleet import labels, features


def prepare_labels(monkeypatch, tmp_path, telemetry, repairs):
    telemetry_path = tmp_path / "telemetry.csv"
    repairs_path = tmp_path / "repairs.csv"

    pd.DataFrame(telemetry).to_csv(telemetry_path, index=False)
    pd.DataFrame(repairs).to_csv(repairs_path, index=False)

    monkeypatch.setattr(labels, "TELEMETRY_FILE", telemetry_path)
    monkeypatch.setattr(labels, "REPAIRS_FILE", repairs_path)
    monkeypatch.setattr(labels, "OUTPUT_FILE", tmp_path / "labels.csv")
    monkeypatch.setattr(labels, "AUDIT_FILE", tmp_path / "audit.json")

    return labels.build_labeled_dataset()


@pytest.mark.parametrize(
    "repair_date,planned,vehicle,expected",
    [
        ("2025-01-01", "N", "V001", 0),
        ("2025-01-02", "N", "V001", 1),
        ("2025-01-15", "N", "V001", 1),
        ("2025-01-16", "N", "V001", 0),
        ("2025-01-05", "Y", "V001", 0),
        ("2025-01-05", "N", "V002", 0),
    ],
)
def test_label_boundaries(
    monkeypatch, tmp_path, repair_date, planned, vehicle, expected
):
    telemetry = [
        {"vehicle_id": "V001", "date": "2025-01-01"},
        {"vehicle_id": "V999", "date": "2025-01-31"},
    ]

    repairs = [
        {
            "vehicle_id": vehicle,
            "repair_date": repair_date,
            "planned": planned,
        },
        {
            "vehicle_id": "V999",
            "repair_date": "2025-01-31",
            "planned": "Y",
        },
    ]

    result, audit = prepare_labels(
        monkeypatch, tmp_path, telemetry, repairs
    )

    assert len(result) == 1
    assert result.iloc[0][labels.TARGET_COLUMN] == expected


def test_incomplete_label_window(monkeypatch, tmp_path):
    telemetry = [
        {"vehicle_id": "V001", "date": date}
        for date in ["2025-01-17", "2025-01-18", "2025-01-31"]
    ]

    repairs = [
        {
            "vehicle_id": "V001",
            "repair_date": "2025-01-31",
            "planned": "N",
        }
    ]

    result, audit = prepare_labels(
        monkeypatch, tmp_path, telemetry, repairs
    )

    assert len(result) == 1
    assert result.iloc[0]["date"] == pd.Timestamp("2025-01-17")
    assert result.iloc[0][labels.TARGET_COLUMN] == 1
    assert audit["excluded_incomplete_window_rows"] == 2


def test_duplicate_telemetry_rejected(monkeypatch, tmp_path):
    telemetry = [
        {"vehicle_id": "V001", "date": "2025-01-01"},
        {"vehicle_id": "V001", "date": "2025-01-01"},
        {"vehicle_id": "V001", "date": "2025-01-31"},
    ]

    repairs = [
        {
            "vehicle_id": "V001",
            "repair_date": "2025-01-31",
            "planned": "N",
        }
    ]

    with pytest.raises(ValueError, match="duplicate"):
        prepare_labels(monkeypatch, tmp_path, telemetry, repairs)


def test_future_data_cannot_change_past_features(
    monkeypatch, tmp_path
):
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"

    monkeypatch.setattr(features, "INPUT_PATH", input_path)
    monkeypatch.setattr(features, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(
        features, "AUDIT_PATH", tmp_path / "audit.json"
    )

    base = {
        "vehicle_id": "V001",
        "last_service_date": "2024-12-01",
        "last_service_odometer_km": 9000,
        "km_today": 100,
        "engine_hours_today": 3,
        "idle_min": 20,
        "avg_speed_kmh": 40,
        "harsh_brake_count": 2,
        "harsh_accel_count": 1,
        "max_engine_temp_c": 95,
        "min_oil_pressure_kpa": 210,
        "min_battery_v": 12.5,
        "min_tire_pressure_kpa": 230,
        "fuel_l_per_100km": 18,
        "active_fault_codes": 0,
        "cargo_load_pct": 40,
        "ambient_temp_c": 20,
        features.TARGET: 0,
    }

    rows = pd.DataFrame([
        dict(base, date="2025-01-01", odometer_km=10000),
        dict(base, date="2025-01-02", odometer_km=10100),
        dict(base, date="2025-01-03", odometer_km=10200),
    ])

    rows.to_csv(input_path, index=False)
    features.build_features()
    original = pd.read_csv(output_path)

    rows.loc[2, "odometer_km"] = 100
    rows.loc[2, "km_today"] = 9999
    rows.loc[2, "min_oil_pressure_kpa"] = -999
    rows.loc[2, "min_battery_v"] = -999
    rows.loc[2, "last_service_date"] = "2026-01-01"

    rows.to_csv(input_path, index=False)
    features.build_features()
    modified = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(
        original.iloc[:2], modified.iloc[:2]
    )

    assert pd.isna(modified.iloc[2]["odometer_km"])
    assert pd.isna(modified.iloc[2]["km_today"])
    assert pd.isna(modified.iloc[2]["service_age_days"])
    assert pd.isna(modified.iloc[2]["min_oil_pressure_kpa"])
    assert pd.isna(modified.iloc[2]["min_battery_v"])
    assert "last_service_date" not in modified.columns
    assert "last_service_odometer_km" not in modified.columns
