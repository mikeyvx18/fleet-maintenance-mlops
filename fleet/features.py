from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "artifacts" / "processed"

INPUT_PATH = PROCESSED_DIR / "model_dataset.csv"
OUTPUT_PATH = PROCESSED_DIR / "features_dataset.csv"
AUDIT_PATH = PROCESSED_DIR / "feature_cleaning_audit.json"

TARGET = "target_unplanned_repair_14d"

SENTINEL_COLUMNS = [
    "min_oil_pressure_kpa",
    "min_battery_v",
    "fuel_l_per_100km",
]


def clean_feature_values(frame):
    """Apply the same point-in-time cleaning to labeled and unlabeled telemetry."""
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)

    # Record invalid daily-distance values.
    negative_km = df["km_today"] < 0
    excessive_km = df["km_today"] > 1000

    # Identify implausible odometer decreases using past observations only.
    grouped = df.groupby("vehicle_id", sort=False)

    previous_odometer = grouped["odometer_km"].shift(1)
    odometer_drop = df["odometer_km"] - previous_odometer

    odometer_anomaly = odometer_drop < -1000

    # Apply corrections only to the affected feature values.
    df.loc[odometer_anomaly, "odometer_km"] = np.nan
    df.loc[negative_km | excessive_km, "km_today"] = np.nan

    # Convert known sentinel values into missing observations.
    sentinel_counts = {}

    for column in SENTINEL_COLUMNS:
        sentinel_counts[column] = int((df[column] == -999).sum())
        df.loc[df[column] == -999, column] = np.nan

    # Derive service age using information available on the observation date.
    service_date = pd.to_datetime(df["last_service_date"], errors="coerce")

    df["service_age_days"] = (
        df["date"] - service_date
    ).dt.days

    # Do not allow impossible negative service ages.
    invalid_service_age = df["service_age_days"] < 0
    df.loc[invalid_service_age, "service_age_days"] = np.nan

    return df, {
        "odometer_decreases_over_1000_km_set_missing": int(odometer_anomaly.sum()),
        "negative_daily_distance_set_missing": int(negative_km.sum()),
        "daily_distance_over_1000_km_set_missing": int(excessive_km.sum()),
        "sentinel_values_set_missing": sentinel_counts,
        "invalid_service_age_set_missing": int(invalid_service_age.sum()),
    }


def build_features():
    df, counts = clean_feature_values(pd.read_csv(INPUT_PATH, parse_dates=["date"]))
    original_rows = len(df)

    # Build a separate modeling dataset.
    excluded_columns = [
        "date",
        "vehicle_id",
        "last_service_date",
        "last_service_odometer_km",
    ]

    features = df.drop(columns=excluded_columns)

    # Keep target separate from model inputs.
    if TARGET not in features.columns:
        raise ValueError(f"Target column missing: {TARGET}")

    X = features.drop(columns=[TARGET])
    y = features[TARGET]

    if X.columns.isin([TARGET]).any():
        raise ValueError("Target leakage detected in feature columns.")

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary values 0 and 1.")

    # Recombine features and target for downstream chronological splitting.
    output = X.copy()
    output[TARGET] = y
    output.insert(0, "date", df["date"].values)
    output.insert(1, "vehicle_id", df["vehicle_id"].values)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    audit = {
        "status": "success",
        "input_file": str(INPUT_PATH),
        "output_file": str(OUTPUT_PATH),
        "rows_before": int(original_rows),
        "rows_after": int(len(output)),
        "rows_removed": int(original_rows - len(output)),
        **counts,
        "service_age_feature_created": True,
        "excluded_from_model_features": excluded_columns,
        "target_column": TARGET,
        "feature_columns": X.columns.tolist(),
        "missing_values_after_cleaning": {
            column: int(count)
            for column, count in output.isna().sum().items()
            if count > 0
        },
        "cleaning_policy": (
            "Odometer decreases greater than 1,000 km compared with "
            "the previous observation for the same vehicle are set "
            "to missing using past observations only; no future "
            "observations are used. Other invalid individual "
            "measurements are set to missing. Rows are retained. "
            "Imputation is deferred to the training-only model pipeline."
        ),
    }

    AUDIT_PATH.write_text(json.dumps(audit, indent=2))

    print("=" * 75)
    print("FEATURE CLEANING COMPLETED")
    print("=" * 75)
    print("Input rows:", original_rows)
    print("Output rows:", len(output))
    print("Rows removed:", original_rows - len(output))
    print("Odometer decreases over 1,000 km set missing:", counts["odometer_decreases_over_1000_km_set_missing"])
    print("Negative daily distances set missing:", counts["negative_daily_distance_set_missing"])
    print("Daily distances over 1,000 km set missing:", counts["daily_distance_over_1000_km_set_missing"])
    print("Sentinel values set missing:", counts["sentinel_values_set_missing"])
    print("Invalid service ages set missing:", counts["invalid_service_age_set_missing"])
    print("Feature count:", len(X.columns))
    print("Target:", TARGET)
    print("Output:", OUTPUT_PATH)
    print("Audit:", AUDIT_PATH)


if __name__ == "__main__":
    build_features()
