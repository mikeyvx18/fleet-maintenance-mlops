from pathlib import Path

import pandas as pd
import pytest

from fleet.ingest import (
    DataValidationError,
    TELEMETRY_REQUIRED,
    normalize_vehicle_id,
    normalize_dates,
    read_csv_with_retry,
    load_telemetry_file,
    validate_and_deduplicate_telemetry,
    validate_repairs,
)


def test_vehicle_id_normalization():
    assert normalize_vehicle_id(" v-007 ") == "V007"
    assert normalize_vehicle_id(None) == ""


def test_invalid_date_is_rejected():
    frame = pd.DataFrame({"date": ["invalid-date"]})

    with pytest.raises(DataValidationError):
        normalize_dates(frame, "date", Path("test.csv"))


def test_missing_file_retries(tmp_path, monkeypatch):
    delays = []
    monkeypatch.setattr("fleet.ingest.time.sleep", delays.append)

    with pytest.raises(DataValidationError, match="3 attempts"):
        read_csv_with_retry(tmp_path / "missing.csv")

    assert delays == [1, 2]


def test_missing_required_columns(tmp_path):
    path = tmp_path / "telemetry.csv"

    pd.DataFrame({
        "vehicle_id": ["V001"]
    }).to_csv(path, index=False)

    with pytest.raises(DataValidationError, match="missing"):
        load_telemetry_file(path, {"V001": "V001"})


def test_october_temperature_conversion(tmp_path):
    path = tmp_path / "telemetry_2025-10.csv"

    row = dict.fromkeys(TELEMETRY_REQUIRED, 1)
    row.update({
        "vehicle_id": "V-001",
        "date": "15/10/2025",
        "last_service_date": "2025-10-01",
        "max_engine_temp_f": 212,
    })

    pd.DataFrame([row]).to_csv(path, index=False)

    result = load_telemetry_file(path, {"V001": "V001"})

    assert result.iloc[0]["max_engine_temp_c"] == pytest.approx(100)
    assert result.iloc[0]["date"] == pd.Timestamp("2025-10-15")
    assert "max_engine_temp_f" not in result.columns


def test_duplicate_telemetry_removed():
    row = {
        "vehicle_id": "V001",
        "date": pd.Timestamp("2025-07-01"),
        "source_file": "telemetry_2025-07.csv",
        "km_today": 100,
    }

    frame = pd.DataFrame([row, row])

    cleaned, audit = validate_and_deduplicate_telemetry(frame)

    assert len(cleaned) == 1
    assert audit["exact_duplicate_rows_removed"] == 1


def test_conflicting_telemetry_rejected():
    frame = pd.DataFrame({
        "vehicle_id": ["V001", "V001"],
        "date": [pd.Timestamp("2025-07-01")] * 2,
        "source_file": ["telemetry_2025-07.csv"] * 2,
        "km_today": [100, 500],
    })

    with pytest.raises(DataValidationError, match="Conflicting"):
        validate_and_deduplicate_telemetry(frame)


def test_duplicate_repair_ids_rejected():
    frame = pd.DataFrame({
        "repair_id": ["R001", "R001"],
        "planned": ["N", "N"],
        "repair_date": [pd.Timestamp("2025-07-01")] * 2,
    })

    with pytest.raises(DataValidationError, match="Duplicate repair"):
        validate_repairs(frame)
