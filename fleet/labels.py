"""Create leakage-safe 14-day unplanned-repair prediction labels."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "artifacts" / "processed"

TELEMETRY_FILE = PROCESSED_DIR / "telemetry_clean.csv"
REPAIRS_FILE = PROCESSED_DIR / "repairs_clean.csv"
OUTPUT_FILE = PROCESSED_DIR / "model_dataset.csv"
AUDIT_FILE = PROCESSED_DIR / "label_audit.json"

TARGET_COLUMN = "target_unplanned_repair_14d"
HORIZON_DAYS = 14


def build_labeled_dataset() -> tuple[pd.DataFrame, dict]:
    """Label each telemetry observation using the next 14 calendar days."""

    if not TELEMETRY_FILE.exists():
        raise FileNotFoundError(f"Missing telemetry file: {TELEMETRY_FILE}")

    if not REPAIRS_FILE.exists():
        raise FileNotFoundError(f"Missing repairs file: {REPAIRS_FILE}")

    telemetry = pd.read_csv(TELEMETRY_FILE)
    repairs = pd.read_csv(REPAIRS_FILE)

    required_telemetry = {"date", "vehicle_id"}
    required_repairs = {"vehicle_id", "repair_date", "planned"}

    if not required_telemetry.issubset(telemetry.columns):
        raise ValueError("Telemetry is missing date or vehicle_id.")

    if not required_repairs.issubset(repairs.columns):
        raise ValueError("Repairs are missing required label columns.")

    if TARGET_COLUMN in telemetry.columns:
        raise ValueError(f"{TARGET_COLUMN} already exists in telemetry.")

    telemetry["date"] = pd.to_datetime(
        telemetry["date"], errors="coerce"
    ).dt.normalize()

    repairs["repair_date"] = pd.to_datetime(
        repairs["repair_date"], errors="coerce"
    ).dt.normalize()

    if telemetry["date"].isna().any():
        raise ValueError("Telemetry contains invalid dates.")

    if repairs["repair_date"].isna().any():
        raise ValueError("Repairs contain invalid dates.")

    if telemetry[["date", "vehicle_id"]].isna().any().any():
        raise ValueError("Telemetry contains missing date or vehicle IDs.")

    if repairs[["repair_date", "vehicle_id", "planned"]].isna().any().any():
        raise ValueError("Repairs contain missing label fields.")

    if telemetry.duplicated(["vehicle_id", "date"]).any():
        raise ValueError("Telemetry contains duplicate vehicle/date keys.")

    # The repair feed must be complete through the end of its available
    # date range. The final 14 days cannot receive reliable labels.
    coverage_end = min(
        telemetry["date"].max(),
        repairs["repair_date"].max(),
    )
    last_label_date = coverage_end - pd.Timedelta(days=HORIZON_DAYS)

    eligible_mask = telemetry["date"] <= last_label_date
    labeled = telemetry.loc[eligible_mask].copy()

    if labeled.empty:
        raise ValueError("No telemetry rows have a complete 14-day label window.")

    # Only unplanned repairs create positive labels.
    unplanned = repairs.loc[
        repairs["planned"].astype(str).str.strip().str.upper().eq("N"),
        ["vehicle_id", "repair_date"],
    ].copy()

    # Build a sorted array of unplanned repair dates for each vehicle.
    repair_dates_by_vehicle = {
        vehicle_id: np.sort(
            group["repair_date"].to_numpy(dtype="datetime64[ns]")
        )
        for vehicle_id, group in unplanned.groupby("vehicle_id")
    }

    labels = np.zeros(len(labeled), dtype=np.int8)

    # For each vehicle observation, find the first unplanned repair
    # on or after the following day. It is positive if that repair
    # occurs no later than day 14.
    for vehicle_id, index in labeled.groupby("vehicle_id").groups.items():
        dates = labeled.loc[index, "date"].to_numpy(
            dtype="datetime64[ns]"
        )

        repair_dates = repair_dates_by_vehicle.get(
            vehicle_id,
            np.array([], dtype="datetime64[ns]"),
        )

        first_allowed = dates + np.timedelta64(1, "D")
        last_allowed = dates + np.timedelta64(HORIZON_DAYS, "D")

        positions = np.searchsorted(
            repair_dates, first_allowed, side="left"
        )

        has_repair = positions < len(repair_dates)
        positive = np.zeros(len(dates), dtype=bool)

        if has_repair.any():
            candidate_dates = repair_dates[positions[has_repair]]
            positive[has_repair] = (
                candidate_dates <= last_allowed[has_repair]
            )

        labels[labeled.index.get_indexer(index)] = positive.astype(np.int8)

    labeled[TARGET_COLUMN] = labels

    # Explicitly check the output target and date coverage.
    if labeled[TARGET_COLUMN].isna().any():
        raise ValueError("Generated target contains missing values.")

    if not labeled[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    if labeled["date"].max() > last_label_date:
        raise ValueError("Rows without a complete 14-day window were included.")

    labeled = labeled.sort_values(
        ["date", "vehicle_id"]
    ).reset_index(drop=True)

    positive_count = int(labeled[TARGET_COLUMN].sum())
    negative_count = int((labeled[TARGET_COLUMN] == 0).sum())

    audit = {
        "status": "success",
        "prediction_horizon_days": HORIZON_DAYS,
        "prediction_window": "day t+1 through day t+14 inclusive",
        "same_day_repairs_counted": False,
        "positive_event_definition": "At least one unplanned repair (planned=N)",
        "telemetry_input_rows": int(len(telemetry)),
        "labeled_rows": int(len(labeled)),
        "excluded_incomplete_window_rows": int((~eligible_mask).sum()),
        "coverage_end_date": coverage_end.strftime("%Y-%m-%d"),
        "last_eligible_prediction_date": last_label_date.strftime("%Y-%m-%d"),
        "label_date_min": labeled["date"].min().strftime("%Y-%m-%d"),
        "label_date_max": labeled["date"].max().strftime("%Y-%m-%d"),
        "positive_rows": positive_count,
        "negative_rows": negative_count,
        "positive_rate": round(positive_count / len(labeled), 6),
        "unique_vehicles": int(labeled["vehicle_id"].nunique()),
        "target_column": TARGET_COLUMN,
        "repair_columns_used_only_for_labeling": [
            "vehicle_id", "repair_date", "planned"
        ],
        "excluded_from_model_features": [
            "driver_id", "driver_name", "firmware_version",
            "repair_id", "repair_date", "repair_type",
            "planned", "cost_usd", "downtime_days",
        ],
    }

    labeled.to_csv(OUTPUT_FILE, index=False)

    import json

    AUDIT_FILE.write_text(json.dumps(audit, indent=2) + "\n")

    return labeled, audit


if __name__ == "__main__":
    dataset, report = build_labeled_dataset()

    print("\nLABEL GENERATION SUCCEEDED")
    print(f"Labeled rows: {len(dataset):,}")
    print(f"Positive labels: {report['positive_rows']:,}")
    print(f"Negative labels: {report['negative_rows']:,}")
    print(f"Positive rate: {report['positive_rate']:.2%}")
    print(f"Last eligible prediction date: {report['last_eligible_prediction_date']}")
    print(f"Dataset: {OUTPUT_FILE}")
    print(f"Audit: {AUDIT_FILE}")
