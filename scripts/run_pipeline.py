import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("Dataset version verification", "scripts/rebuild_dataset_versions.py"),
    ("Data ingestion", "scripts/run_ingestion.py"),
    ("Label generation", "-m", "fleet.labels"),
    ("Feature engineering", "-m", "fleet.features"),
    ("Chronological splitting", "-m", "fleet.split_data"),
    ("Model training", "-m", "fleet.train_models"),
    ("Threshold tuning", "-m", "fleet.tune_thresholds"),
    ("Paired model comparison", "-m", "fleet.paired_model_comparison"),
    ("Model selection and approval", "-m", "fleet.select_model", "--approve-initial"),
    ("Test evaluation", "-m", "fleet.evaluate_test"),
    ("Evaluation figures", "-m", "fleet.plot_evaluation"),
    ("MLflow registration", "-m", "fleet.track_experiment"),
    ("Model monitoring", "-m", "fleet.monitoring"),
    ("Monthly monitoring and challenger decisions", "-m", "fleet.monitoring", "--monthly"),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--approve-initial",
        action="store_true",
        required=True,
        help="Explicitly authorize eligible initial champion promotion."
    )
    parser.parse_args()

    if (ROOT / "artifacts/reports/deployment_config.json").exists():
        raise RuntimeError(
            "Existing deployment found. Run this initial-training "
            "pipeline in a fresh clone to preserve the champion."
        )

    start = time.perf_counter()

    for index, (name, *command) in enumerate(STEPS, 1):
        print(f"\n[{index}/{len(STEPS)}] {name}", flush=True)

        subprocess.run(
            [sys.executable, *command],
            cwd=ROOT,
            check=True
        )

        print(f"COMPLETED: {name}", flush=True)

    elapsed = time.perf_counter() - start

    print("\nEND-TO-END PIPELINE COMPLETED")
    print(f"Total execution time: {elapsed:.2f} seconds")

if __name__ == "__main__":
    main()
