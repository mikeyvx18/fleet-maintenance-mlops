from pathlib import Path
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature


ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS = ROOT / "artifacts"
MODELS = ARTIFACTS / "models"
REPORTS = ARTIFACTS / "reports"

TRACKING_DIR = ROOT / "mlruns"
EXPERIMENT_NAME = "fleet-maintenance-final-project"
REGISTERED_MODEL_NAME = "FleetMaintenanceModel"

TRAIN_FILE = ARTIFACTS / "splits" / "train.csv"

TRAINING_METADATA = REPORTS / "training_metadata.json"
MODEL_SELECTION = REPORTS / "model_selection.json"
TEST_METRICS = REPORTS / "final_test_metrics.json"

DEPLOYMENT_CONFIG = REPORTS / "deployment_config.json"

ARTIFACT_FILES = [
    REPORTS / "validation_model_comparison.csv",
    REPORTS / "recall_constrained_comparison.csv",
    REPORTS / "paired_bootstrap_comparison.csv",
    REPORTS / "paired_bootstrap_metadata.json",
    REPORTS / "model_selection.json",
    REPORTS / "final_test_metrics.json",
    REPORTS / "final_test_classification_report.txt",
    REPORTS / "training_metadata.json",
]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r") as file:
        return json.load(file)


def main():
    # --------------------------------------------------
    # LOAD AND VALIDATE PROJECT METADATA
    # --------------------------------------------------

    training_metadata = load_json(TRAINING_METADATA)
    selection = load_json(MODEL_SELECTION)
    test_metrics = load_json(TEST_METRICS)

    if selection.get("final_champion_confirmed") is not True:
        raise RuntimeError("Champion approval is required.")

    if selection.get("approval", {}).get("approved") is not True:
        raise RuntimeError("Explicit operator approval is missing.")

    if selection.get("promotion_evidence", {}).get(
        "promotion_eligible"
    ) is not True:
        raise RuntimeError("Candidate failed the promotion gate.")

    if selection.get("champion_model") != selection.get("candidate_model"):
        raise RuntimeError("Approved champion does not match candidate.")


    if selection.get("test_data_used") is not False:
        raise ValueError(
            "Model selection metadata indicates test-data use."
        )

    if selection.get("selection_dataset") != "validation":
        raise ValueError(
            "The candidate must be selected using validation data."
        )

    if test_metrics.get("test_data_used_for_model_selection") is not False:
        raise ValueError(
            "Test metrics indicate test-data use for model selection."
        )

    candidate_model = selection.get("candidate_model")

    allowed_models = {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }

    if candidate_model not in allowed_models:
        raise ValueError(
            f"Unsupported selected model: {candidate_model}"
        )

    threshold = float(selection["threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Selected threshold must be between 0 and 1.")

    if float(selection["recall"]) < 0.70 - 1e-9:
        raise ValueError(
            "Selected model does not satisfy minimum recall of 0.70."
        )

    # --------------------------------------------------
    # LOAD THE ACTUALLY SELECTED MODEL
    # --------------------------------------------------

    model_file = MODELS / f"{candidate_model}.joblib"

    if not model_file.exists():
        raise FileNotFoundError(
            f"Selected model file not found: {model_file}"
        )

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training split not found: {TRAIN_FILE}"
        )

    model = joblib.load(model_file)

    feature_names = training_metadata.get("features")

    if not feature_names:
        raise ValueError("Training metadata contains no feature list.")

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Training feature list contains duplicates.")

    train = pd.read_csv(TRAIN_FILE)

    missing_features = set(feature_names) - set(train.columns)

    if missing_features:
        raise ValueError(
            "Training data is missing model features: "
            f"{sorted(missing_features)}"
        )

    # Only model input features are included.
    # IDs, dates, driver names, and target labels are excluded.
    input_example = train[feature_names].head(5).copy()

    if input_example.empty:
        raise ValueError("Cannot create an MLflow example from empty data.")

    predictions_example = model.predict(input_example)
    signature = infer_signature(input_example, predictions_example)

    # --------------------------------------------------
    # CONFIGURE MLFLOW
    # --------------------------------------------------

    TRACKING_DIR.mkdir(parents=True, exist_ok=True)

    tracking_uri = TRACKING_DIR.resolve().as_uri()

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.sklearn.autolog(disable=True)

    # --------------------------------------------------
    # LOG RUN AND REGISTER SELECTED MODEL
    # --------------------------------------------------

    run_name = f"{candidate_model}-approved-champion"

    with mlflow.start_run(run_name=run_name) as run:

        mlflow.set_tags({
            "project": "Fleet Maintenance Prediction",
            "model": candidate_model,
            "selection_status": "initial_champion_approved",
            "selection_dataset": "validation",
            "evaluation_dataset": "chronological_test",
            "data_type": "synthetic_course_dataset",
            "test_used_for_selection": "false",
            "pii_in_model_features": "false",
        })

        mlflow.log_params({
            "model_type": candidate_model,
            "selection_objective": selection["selection_objective"],
            "decision_threshold": threshold,
            "minimum_recall": 0.70,
            "prediction_horizon_days": 14,
            "training_rows": int(training_metadata["training_rows"]),
            "validation_rows": int(training_metadata["validation_rows"]),
            "feature_count": int(training_metadata["feature_count"]),
            "random_state": int(training_metadata["random_state"]),
            "paired_comparison": "vehicle_cluster_bootstrap",
            "bootstrap_replicates": 2000,
        })

        # Validation metrics used for candidate selection.
        for metric in ("precision", "recall", "f1"):
            mlflow.log_metric(
                f"validation_{metric}",
                float(selection[metric]),
            )

        mlflow.log_metric("validation_threshold", threshold)

        mlflow.log_artifact(str(ROOT / "rules.yaml"))

        evidence = selection["promotion_evidence"]

        mlflow.log_metric(
            "baseline_f1", evidence["baseline_f1"]
        )
        mlflow.log_metric(
            "promotion_f1_improvement", evidence["f1_improvement"]
        )
        mlflow.log_metric(
            "promotion_ci_lower", evidence["confidence_interval_95"][0]
        )
        mlflow.log_metric(
            "promotion_ci_upper", evidence["confidence_interval_95"][1]
        )
        mlflow.set_tag("human_approval", "true")
        mlflow.set_tag("historical_precommit_verified", "false")


        # Final test metrics are logged as evaluation only.
        for key, value in test_metrics.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                mlflow.log_metric(f"test_{key}", float(value))

        for artifact in ARTIFACT_FILES:
            if artifact.exists():
                mlflow.log_artifact(
                    str(artifact),
                    artifact_path="evaluation_reports",
                )

        mlflow.log_dict(
            {
                "model_name": REGISTERED_MODEL_NAME,
                "candidate_model": candidate_model,
                "selection_status": "initial_champion_approved",
                "selection_rule": selection["selection_objective"],
                "threshold": threshold,
                "test_data_used_for_selection": False,
                "features": feature_names,
                "excluded_personal_information": [
                    "driver_id",
                    "driver_name",
                ],
            },
            "model_registration_metadata.json",
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            signature=signature,
            input_example=input_example,
        )

        run_id = run.info.run_id

    # --------------------------------------------------
    # VERIFY EXACT REGISTERED MODEL VERSION
    # --------------------------------------------------

    client = mlflow.tracking.MlflowClient()

    versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    matching_versions = [
        version
        for version in versions
        if version.run_id == run_id
    ]

    if len(matching_versions) != 1:
        raise RuntimeError(
            "Could not uniquely identify the model version "
            "registered by this MLflow run."
        )

    registered_version = matching_versions[0]

    if registered_version.status != "READY":
        raise RuntimeError(
            "Registered model version is not ready: "
            f"{registered_version.status}"
        )


    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        registered_version.version
    )

    deployment_config = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "model_version": str(registered_version.version),
        "candidate_model": candidate_model,
        "threshold": threshold,
        "features": feature_names,
        "selection_dataset": "validation",
        "selection_objective": selection["selection_objective"],
        "minimum_recall_requirement": 0.70,
        "test_data_used_for_selection": False,
        "mlflow_run_id": run_id,
        "tracking_uri": tracking_uri,
        "model_uri": (
            f"models:/{REGISTERED_MODEL_NAME}/"
            f"{registered_version.version}"
        ),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    temporary_config = DEPLOYMENT_CONFIG.with_suffix(".tmp")

    temporary_config.write_text(
        json.dumps(deployment_config, indent=4)
    )

    temporary_config.replace(DEPLOYMENT_CONFIG)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("=" * 70)
    print("MLFLOW MODEL REGISTRATION COMPLETED")
    print("=" * 70)
    print("Experiment:", EXPERIMENT_NAME)
    print("Run ID:", run_id)
    print("Tracking URI:", tracking_uri)
    print("Selected candidate:", candidate_model)
    print("Registered model:", REGISTERED_MODEL_NAME)
    print("Registered version:", registered_version.version)
    print("Decision threshold:", threshold)
    print("Deployment configuration:", DEPLOYMENT_CONFIG)
    print("\nDeployment configuration:")
    print(json.dumps(deployment_config, indent=4))


if __name__ == "__main__":
    main()
