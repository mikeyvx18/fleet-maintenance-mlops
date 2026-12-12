import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_DIR / "artifacts" / "processed" / "features_dataset.csv"
OUTPUT_DIR = PROJECT_DIR / "artifacts" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CHRONOLOGICAL PARTITION DATES
# --------------------------------------------------

TRAIN_START = "2025-01-01"
TRAIN_END = "2025-08-31"

VALIDATION_START = "2025-09-15"
VALIDATION_END = "2025-10-31"

TEST_START = "2025-11-15"
TEST_END = "2025-12-17"

TARGET = "target_unplanned_repair_14d"


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

required_columns = {"date", "vehicle_id", TARGET}
missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

df["date"] = pd.to_datetime(df["date"], errors="coerce")

if df["date"].isna().any():
    raise ValueError("The dataset contains invalid or missing dates.")

if df[TARGET].isna().any():
    raise ValueError("The target contains missing values.")

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("The target must contain only 0 and 1.")

if df.duplicated(["vehicle_id", "date"]).any():
    raise ValueError("Duplicate vehicle/date records detected.")

df = df.sort_values(["date", "vehicle_id"]).reset_index(drop=True)


# --------------------------------------------------
# CREATE CHRONOLOGICAL PARTITIONS
# --------------------------------------------------

train_mask = (
    (df["date"] >= TRAIN_START)
    & (df["date"] <= TRAIN_END)
)

validation_mask = (
    (df["date"] >= VALIDATION_START)
    & (df["date"] <= VALIDATION_END)
)

test_mask = (
    (df["date"] >= TEST_START)
    & (df["date"] <= TEST_END)
)

train_df = df.loc[train_mask].copy()
validation_df = df.loc[validation_mask].copy()
test_df = df.loc[test_mask].copy()

assigned = train_mask | validation_mask | test_mask
embargo_df = df.loc[~assigned].copy()


# --------------------------------------------------
# VALIDATE PARTITIONS
# --------------------------------------------------

partitions = {
    "train": train_df,
    "validation": validation_df,
    "test": test_df,
}

for name, part in partitions.items():
    if part.empty:
        raise ValueError(f"{name} partition is empty.")

    if part[TARGET].nunique() != 2:
        raise ValueError(
            f"{name} partition does not contain both target classes."
        )

    print(f"\n{name.upper()} PARTITION")
    print(f"Rows: {len(part):,}")
    print(f"Date range: {part['date'].min().date()} to {part['date'].max().date()}")
    print(f"Positive cases: {int(part[TARGET].sum()):,}")
    print(f"Negative cases: {int((part[TARGET] == 0).sum()):,}")
    print(f"Positive rate: {part[TARGET].mean():.4%}")


# Confirm chronological ordering and embargo boundaries.
assert train_df["date"].max() < validation_df["date"].min()
assert validation_df["date"].max() < test_df["date"].min()

assert (
    validation_df["date"].min() - train_df["date"].max()
).days == 15

assert (
    test_df["date"].min() - validation_df["date"].max()
).days == 15

assert len(train_df) + len(validation_df) + len(test_df) + len(embargo_df) == len(df)


# --------------------------------------------------
# SAVE PARTITIONS
# --------------------------------------------------

for name, part in partitions.items():
    output_file = OUTPUT_DIR / f"{name}.csv"
    part.to_csv(output_file, index=False)
    print(f"Saved: {output_file}")


# --------------------------------------------------
# SAVE SPLIT AUDIT
# --------------------------------------------------

audit = {
    "status": "success",
    "strategy": "chronological_split_with_14_day_embargo",
    "target": TARGET,
    "prediction_horizon_days": 14,
    "input_rows": int(len(df)),
    "embargo_rows_excluded": int(len(embargo_df)),
    "partitions": {},
}

for name, part in partitions.items():
    audit["partitions"][name] = {
        "rows": int(len(part)),
        "start_date": str(part["date"].min().date()),
        "end_date": str(part["date"].max().date()),
        "positive_cases": int(part[TARGET].sum()),
        "negative_cases": int((part[TARGET] == 0).sum()),
        "positive_rate": round(float(part[TARGET].mean()), 6),
    }

audit_file = OUTPUT_DIR / "split_audit.json"

with open(audit_file, "w") as f:
    json.dump(audit, f, indent=4)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("CHRONOLOGICAL SPLITTING COMPLETED SUCCESSFULLY")
print("=" * 55)

print(f"Original rows: {len(df):,}")
print(f"Training rows: {len(train_df):,}")
print(f"Validation rows: {len(validation_df):,}")
print(f"Test rows: {len(test_df):,}")
print(f"Embargo rows excluded: {len(embargo_df):,}")

print(f"\nAudit file: {audit_file}")
print(f"Output directory: {OUTPUT_DIR}")

print("\nALL CHRONOLOGICAL SPLIT CHECKS PASSED")
