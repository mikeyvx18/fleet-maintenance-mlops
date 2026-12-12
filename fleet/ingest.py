"""Fleet maintenance data ingestion, normalization, and validation."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "project" / "data"
HISTORY_DIR = DATA_DIR / "history"
BATCH_DIR = DATA_DIR / "batches"
OUTPUT_DIR = PROJECT_DIR / "artifacts" / "processed"
LOG_DIR = PROJECT_DIR / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "ingestion.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

TELEMETRY_REQUIRED = {
    "date",
    "vehicle_id",
    "odometer_km",
    "km_today",
    "engine_hours_today",
    "idle_min",
    "avg_speed_kmh",
    "harsh_brake_count",
    "harsh_accel_count",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km",
    "active_fault_codes",
    "cargo_load_pct",
    "ambient_temp_c",
    "last_service_date",
    "last_service_odometer_km",
}

REPAIR_REQUIRED = {
    "repair_id",
    "vehicle_id",
    "repair_date",
    "repair_type",
    "planned",
    "cost_usd",
    "downtime_days",
}

MODEL_EXCLUDED_COLUMNS = {
    "driver_id",
    "driver_name",
    "firmware_version",
}

NUMERIC_COLUMNS = [
    "odometer_km",
    "km_today",
    "engine_hours_today",
    "idle_min",
    "avg_speed_kmh",
    "harsh_brake_count",
    "harsh_accel_count",
    "max_engine_temp_c",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km",
    "cargo_load_pct",
    "ambient_temp_c",
    "last_service_odometer_km",
]


class DataValidationError(Exception):
    """Raised when an input dataset fails validation."""


def read_csv_with_retry(path: Path, attempts: int = 3) -> pd.DataFrame:
    """Read a CSV with limited retries for transient filesystem errors."""
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Required input file not found: {path}")

            return pd.read_csv(path)

        except (OSError, pd.errors.ParserError) as exc:
            last_error = exc
            logger.warning(
                "Read attempt %s/%s failed for %s: %s",
                attempt,
                attempts,
                path,
                exc,
            )
            if attempt < attempts:
                time.sleep(attempt)

    raise DataValidationError(
        f"Could not read {path} after {attempts} attempts: {last_error}"
    )


def normalize_vehicle_id(value: object) -> str:
    """Normalize IDs such as V-007 to V007."""
    if pd.isna(value):
        return ""

    return re.sub(r"[^A-Z0-9]", "", str(value).strip().upper())


def load_vehicle_master() -> tuple[pd.DataFrame, dict[str, str]]:
    path = HISTORY_DIR / "vehicles.csv"
    vehicles = read_csv_with_retry(path)

    required = {"vehicle_id", "vehicle_type", "make", "model_year", "depot", "fuel_type"}
    missing = required - set(vehicles.columns)

    if missing:
        raise DataValidationError(
            f"Vehicle master is missing columns: {sorted(missing)}"
        )

    if vehicles["vehicle_id"].isna().any():
        raise DataValidationError("Vehicle master contains missing vehicle IDs.")

    vehicles["vehicle_id"] = vehicles["vehicle_id"].astype(str).str.strip().str.upper()

    if vehicles["vehicle_id"].duplicated().any():
        raise DataValidationError("Vehicle master contains duplicate vehicle IDs.")

    normalized = vehicles["vehicle_id"].map(normalize_vehicle_id)

    if normalized.duplicated().any():
        raise DataValidationError(
            "Vehicle master contains ambiguous IDs after normalization."
        )

    id_map = dict(zip(normalized, vehicles["vehicle_id"]))

    logger.info("Loaded vehicle master: %s vehicles", len(vehicles))
    return vehicles, id_map


def normalize_dates(df: pd.DataFrame, column: str, path: Path) -> pd.Series:
    """Parse October telemetry's day-first dates and standard dates elsewhere."""
    if path.name == "telemetry_2025-10.csv":
        parsed = pd.to_datetime(df[column], format="%d/%m/%Y", errors="coerce")
    else:
        parsed = pd.to_datetime(df[column], errors="coerce")

    if parsed.isna().any():
        examples = df.loc[parsed.isna(), column].head(5).tolist()
        raise DataValidationError(
            f"{path} contains invalid {column} values. Examples: {examples}"
        )

    return parsed.dt.normalize()


def load_telemetry_file(path: Path, id_map: dict[str, str]) -> pd.DataFrame:
    df = read_csv_with_retry(path)

    missing = TELEMETRY_REQUIRED - set(df.columns)
    if missing:
        raise DataValidationError(
            f"{path} is missing required telemetry columns: {sorted(missing)}"
        )

    df["date"] = normalize_dates(df, "date", path)

    normalized_ids = df["vehicle_id"].map(normalize_vehicle_id)
    unknown = sorted(set(normalized_ids) - set(id_map))

    if unknown:
        raise DataValidationError(
            f"{path} contains vehicle IDs absent from master: {unknown[:10]}"
        )

    df["vehicle_id"] = normalized_ids.map(id_map)

    if path.name == "telemetry_2025-10.csv":
        if "max_engine_temp_f" not in df.columns:
            raise DataValidationError(
                "October telemetry must contain max_engine_temp_f."
            )

        fahrenheit = pd.to_numeric(
            df["max_engine_temp_f"], errors="coerce"
        )

        # Broad plausibility filter; not a manufacturer-specific limit.
        fahrenheit = fahrenheit.where(fahrenheit.between(150, 300))

        df["max_engine_temp_c"] = (fahrenheit - 32) * 5 / 9
        # Keep one canonical temperature feature after unit conversion.
        df = df.drop(columns=["max_engine_temp_f"])

    else:
        if "max_engine_temp_c" not in df.columns:
            raise DataValidationError(
                f"{path} must contain max_engine_temp_c."
            )

        temperature = pd.to_numeric(
            df["max_engine_temp_c"], errors="coerce"
        )

        # Dataset-specific missing-value sentinels.
        df["max_engine_temp_c"] = temperature.replace(
            {-999: float("nan"), 255: float("nan")}
        )

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "last_service_date" in df.columns:
        df["last_service_date"] = pd.to_datetime(
            df["last_service_date"], errors="coerce"
        )

    df["source_file"] = path.name
    return df


def load_repair_file(path: Path, id_map: dict[str, str]) -> pd.DataFrame:
    df = read_csv_with_retry(path)

    missing = REPAIR_REQUIRED - set(df.columns)
    if missing:
        raise DataValidationError(
            f"{path} is missing repair columns: {sorted(missing)}"
        )

    if df["repair_id"].isna().any():
        raise DataValidationError(f"{path} contains missing repair IDs.")

    if df["repair_date"].isna().any():
        raise DataValidationError(f"{path} contains missing repair dates.")

    df["repair_date"] = pd.to_datetime(
        df["repair_date"], errors="coerce"
    ).dt.normalize()

    if df["repair_date"].isna().any():
        raise DataValidationError(f"{path} contains invalid repair dates.")

    normalized_ids = df["vehicle_id"].map(normalize_vehicle_id)
    unknown = sorted(set(normalized_ids) - set(id_map))

    if unknown:
        raise DataValidationError(
            f"{path} contains unknown repair vehicle IDs: {unknown[:10]}"
        )

    df["vehicle_id"] = normalized_ids.map(id_map)

    df["planned"] = df["planned"].astype(str).str.strip().str.upper()

    invalid_planned = sorted(set(df["planned"]) - {"Y", "N"})
    if invalid_planned:
        raise DataValidationError(
            f"{path} has invalid planned values: {invalid_planned}"
        )

    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce")
    df["downtime_days"] = pd.to_numeric(
        df["downtime_days"], errors="coerce"
    )

    df["source_file"] = path.name
    return df


def load_monthly_files(
    directory: Path,
    prefix: str,
    loader,
    id_map: dict[str, str],
) -> pd.DataFrame:
    paths = sorted(directory.glob(f"{prefix}_2025-*.csv"))

    if not paths:
        raise DataValidationError(
            f"No {prefix} input files found in {directory}"
        )

    frames = [loader(path, id_map) for path in paths]

    logger.info(
        "Loaded %s files from %s: %s rows",
        len(paths),
        directory,
        sum(len(frame) for frame in frames),
    )

    return pd.concat(frames, ignore_index=True)


def validate_and_deduplicate_telemetry(
    telemetry: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    audit = {
        "input_rows": int(len(telemetry)),
        "exact_duplicate_rows_removed": 0,
        "firmware_only_duplicate_rows_removed": 0,
        "total_duplicate_rows_removed": 0,
        "august_september_overlap_rows_removed": 0,
        "duplicate_vehicle_date_rows_removed": 0,
        "conflicting_vehicle_date_groups": 0,
    }

    # September includes a confirmed repeat of August observations.
    september_mask = telemetry["source_file"].eq("telemetry_2025-09.csv")
    overlap_mask = (
        september_mask
        & telemetry["date"].between(
            pd.Timestamp("2025-08-27"),
            pd.Timestamp("2025-08-31"),
        )
    )

    audit["august_september_overlap_rows_removed"] = int(overlap_mask.sum())
    telemetry = telemetry.loc[~overlap_mask].copy()

    # First remove truly identical rows, including firmware metadata.
    before = len(telemetry)
    telemetry = telemetry.drop_duplicates()
    audit["exact_duplicate_rows_removed"] = int(before - len(telemetry))

    # Firmware is device metadata, not a model feature. Some July rows
    # differ only by firmware version but contain identical telemetry.
    before = len(telemetry)
    telemetry = telemetry.drop(columns=["firmware_version"], errors="ignore")
    telemetry = telemetry.drop_duplicates()
    audit["firmware_only_duplicate_rows_removed"] = int(before - len(telemetry))

    audit["total_duplicate_rows_removed"] = (
        audit["exact_duplicate_rows_removed"]
        + audit["firmware_only_duplicate_rows_removed"]
    )

    key = ["date", "vehicle_id"]

    compare_columns = [
        column for column in telemetry.columns
        if column != "source_file"
    ]

    grouped = telemetry.groupby(key, dropna=False)
    conflicting = []

    for group_key, group in grouped:
        if len(group) > 1:
            distinct = group[compare_columns].drop_duplicates()
            if len(distinct) > 1:
                conflicting.append(group_key)

    if conflicting:
        audit["conflicting_vehicle_date_groups"] = len(conflicting)
        raise DataValidationError(
            "Conflicting telemetry observations remain for vehicle/date "
            f"keys. Examples: {conflicting[:10]}"
        )

    before = len(telemetry)
    telemetry = telemetry.drop_duplicates(subset=key, keep="first")
    audit["duplicate_vehicle_date_rows_removed"] = int(before - len(telemetry))

    telemetry = telemetry.sort_values(key).reset_index(drop=True)

    if telemetry.duplicated(subset=key).any():
        raise DataValidationError(
            "Duplicate vehicle/date keys remain after deduplication."
        )

    audit["output_rows"] = int(len(telemetry))
    return telemetry, audit


def validate_repairs(repairs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit = {
        "input_rows": int(len(repairs)),
        "duplicate_repair_ids": 0,
        "planned_rows": 0,
        "unplanned_rows": 0,
    }

    duplicate_ids = repairs["repair_id"].duplicated(keep=False)
    audit["duplicate_repair_ids"] = int(duplicate_ids.sum())

    if duplicate_ids.any():
        examples = repairs.loc[duplicate_ids, "repair_id"].head(10).tolist()
        raise DataValidationError(
            f"Duplicate repair IDs detected: {examples}"
        )

    audit["planned_rows"] = int((repairs["planned"] == "Y").sum())
    audit["unplanned_rows"] = int((repairs["planned"] == "N").sum())

    return repairs.sort_values("repair_date").reset_index(drop=True), audit


def write_output(df: pd.DataFrame, path: Path) -> None:
    """Write processed data to a temporary file before replacing output."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False)
    temporary.replace(path)


def run_ingestion() -> dict:
    logger.info("Starting fleet data ingestion.")

    _, id_map = load_vehicle_master()

    history_telemetry = load_monthly_files(
        HISTORY_DIR, "telemetry", load_telemetry_file, id_map
    )
    batch_telemetry = load_monthly_files(
        BATCH_DIR, "telemetry", load_telemetry_file, id_map
    )

    history_repairs = load_monthly_files(
        HISTORY_DIR, "repairs", load_repair_file, id_map
    )
    batch_repairs = load_monthly_files(
        BATCH_DIR, "repairs", load_repair_file, id_map
    )

    telemetry = pd.concat(
        [history_telemetry, batch_telemetry],
        ignore_index=True,
    )

    repairs = pd.concat(
        [history_repairs, batch_repairs],
        ignore_index=True,
    )

    telemetry, telemetry_audit = validate_and_deduplicate_telemetry(
        telemetry
    )
    repairs, repair_audit = validate_repairs(repairs)

    # Driver identity and firmware metadata are excluded from the
    # processed telemetry output.
    telemetry = telemetry.drop(
        columns=list(MODEL_EXCLUDED_COLUMNS),
        errors="ignore",
    )

    telemetry = telemetry.drop(columns=["source_file"], errors="ignore")
    repairs = repairs.drop(columns=["source_file"], errors="ignore")

    write_output(telemetry, OUTPUT_DIR / "telemetry_clean.csv")
    write_output(repairs, OUTPUT_DIR / "repairs_clean.csv")

    audit = {
        "status": "success",
        "vehicle_count": len(id_map),
        "telemetry": telemetry_audit,
        "repairs": repair_audit,
        "telemetry_output_rows": int(len(telemetry)),
        "repair_output_rows": int(len(repairs)),
        "telemetry_date_min": str(telemetry["date"].min().date()),
        "telemetry_date_max": str(telemetry["date"].max().date()),
        "repair_date_min": str(repairs["repair_date"].min().date()),
        "repair_date_max": str(repairs["repair_date"].max().date()),
        "excluded_model_columns": sorted(MODEL_EXCLUDED_COLUMNS),
    }

    audit_path = OUTPUT_DIR / "ingestion_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    logger.info("Telemetry output rows: %s", len(telemetry))
    logger.info("Repair output rows: %s", len(repairs))
    logger.info("Audit report: %s", audit_path)
    logger.info("Fleet data ingestion completed successfully.")

    return audit


if __name__ == "__main__":
    run_ingestion()
