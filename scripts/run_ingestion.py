
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from fleet.ingest import DataValidationError, run_ingestion


def main():
    try:
        audit = run_ingestion()

        print("\nINGESTION SUCCEEDED")
        print(f"Vehicles: {audit['vehicle_count']}")
        print(f"Telemetry rows: {audit['telemetry_output_rows']}")
        print(f"Repair rows: {audit['repair_output_rows']}")
        print("Audit: artifacts/processed/ingestion_audit.json")

    except (DataValidationError, FileNotFoundError) as exc:
        print(f"\nINGESTION FAILED: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

