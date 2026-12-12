import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
REPORT_DIR = ARTIFACT_DIR / "reports"
MODEL_DIR = ARTIFACT_DIR / "models"
SPLIT_DIR = ARTIFACT_DIR / "splits"

TARGET = "target_unplanned_repair_14d"
MINIMUM_RECALL = 0.70

SELECTION_FILE = REPORT_DIR / "model_selection.json"
TRAINING_METADATA_FILE = REPORT_DIR / "training_metadata.json"
TEST_FILE = SPLIT_DIR / "test.csv"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r") as file:
        return json.load(file)


def main():

    # --------------------------------------------------
    # LOAD FROZEN VALIDATION-BASED MODEL SELECTION
    # --------------------------------------------------

    selection = load_json(SELECTION_FILE)
    training_metadata = load_json(TRAINING_METADATA_FILE)

    if selection.get("test_data_used") is not False:
        raise ValueError(
            "Model selection indicates that test data was used."
        )

    if (
        selection.get("final_champion_confirmed") is not True
        or selection.get("approval", {}).get("approved") is not True
        or selection.get("promotion_evidence", {}).get("promotion_eligible") is not True
        or selection.get("champion_model") != selection.get("candidate_model")
    ):
        raise ValueError(
            "Expected an approved and eligible champion before final evaluation."
        )

    if selection.get("selection_dataset") != "validation":
        raise ValueError(
            "Model selection must be based on validation data."
        )

    model_name = selection.get("candidate_model")

    allowed_models = {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }

    if model_name not in allowed_models:
        raise ValueError(
            f"Unsupported selected model: {model_name}"
        )

    threshold = float(selection["threshold"])

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            "Selected threshold must be finite and between 0 and 1."
        )

    if float(selection["recall"]) < MINIMUM_RECALL - 1e-9:
        raise ValueError(
            "Selected validation recall does not satisfy the "
            "minimum recall requirement."
        )

    # --------------------------------------------------
    # LOAD THE SELECTED TRAINED MODEL
    # --------------------------------------------------

    model_path = MODEL_DIR / f"{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Selected model file not found: {model_path}"
        )

    model = joblib.load(model_path)

    feature_columns = training_metadata.get("features")

    if not feature_columns:
        raise ValueError(
            "Training metadata does not contain model features."
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "Training metadata contains duplicate feature names."
        )

    forbidden_features = {
        "date",
        "vehicle_id",
        "driver_id",
        "driver_name",
        TARGET,
    }

    included_forbidden = forbidden_features.intersection(
        feature_columns
    )

    if included_forbidden:
        raise ValueError(
            "Excluded columns found in model features: "
            f"{sorted(included_forbidden)}"
        )

    # --------------------------------------------------
    # LOAD UNTOUCHED CHRONOLOGICAL TEST DATA
    # --------------------------------------------------

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Chronological test dataset not found: {TEST_FILE}"
        )

    test = pd.read_csv(TEST_FILE)

    required_columns = {
        "date",
        "vehicle_id",
        TARGET,
        *feature_columns,
    }

    missing_columns = required_columns - set(test.columns)

    if missing_columns:
        raise ValueError(
            f"Test dataset is missing columns: {sorted(missing_columns)}"
        )

    if test.empty:
        raise ValueError("Test dataset is empty.")

    test["date"] = pd.to_datetime(
        test["date"],
        errors="coerce",
    )

    if test["date"].isna().any():
        raise ValueError("Test dataset contains invalid dates.")

    if test["vehicle_id"].isna().any():
        raise ValueError("Test dataset contains missing vehicle IDs.")

    if test.duplicated(["vehicle_id", "date"]).any():
        raise ValueError(
            "Test dataset contains duplicate vehicle/date records."
        )

    if test[TARGET].isna().any():
        raise ValueError("Test target contains missing values.")

    if not test[TARGET].isin([0, 1]).all():
        raise ValueError("Test target must contain only 0 and 1.")

    X_test = test[feature_columns].copy()
    y_test = test[TARGET].astype(int)

    if X_test.empty:
        raise ValueError("Test feature matrix is empty.")

    if y_test.nunique() != 2:
        raise ValueError(
            "Test dataset must contain both target classes."
        )

    # Verify feature order against the training metadata and model.
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)

        if feature_columns != expected_features:
            raise ValueError(
                "Test features do not match model training features."
            )

    # --------------------------------------------------
    # FINAL TEST PREDICTIONS
    # --------------------------------------------------

    probabilities = model.predict_proba(X_test)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model generated missing or non-finite probabilities."
        )

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(
            "Model probabilities must be between 0 and 1."
        )

    predictions = (probabilities >= threshold).astype(int)

    # --------------------------------------------------
    # CALCULATE FINAL TEST METRICS
    # --------------------------------------------------

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    metrics = {
        "evaluation_status": "completed",
        "model": model_name,
        "evaluation_dataset": "chronological_test",
        "test_start_date": str(test["date"].min().date()),
        "test_end_date": str(test["date"].max().date()),
        "test_rows": int(len(test)),
        "feature_count": int(len(feature_columns)),
        "selection_objective": selection["selection_objective"],
        "minimum_recall_requirement": MINIMUM_RECALL,
        "validation_recall": float(selection["recall"]),
        "threshold_selected_on_validation": threshold,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y_test, probabilities)
        ),
        "specificity": float(specificity),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "test_positive_cases": int(y_test.sum()),
        "test_negative_cases": int((y_test == 0).sum()),
        "test_data_used_for_model_selection": False,
        "threshold_source": "validation_dataset",
    }

    # --------------------------------------------------
    # SAVE FINAL TEST PREDICTIONS
    # --------------------------------------------------

    prediction_output = pd.DataFrame({
        "date": test["date"],
        "vehicle_id": test["vehicle_id"],
        "actual_target": y_test,
        "predicted_probability": probabilities,
        "predicted_target": predictions,
    })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_output.to_csv(
        REPORT_DIR / "final_test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # SAVE FINAL METRICS
    # --------------------------------------------------

    with open(
        REPORT_DIR / "final_test_metrics.json",
        "w",
    ) as file:
        json.dump(metrics, file, indent=4)

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=[
            "No unplanned repair",
            "Unplanned repair",
        ],
        zero_division=0,
    )

    with open(
        REPORT_DIR / "final_test_classification_report.txt",
        "w",
    ) as file:
        file.write(report)

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("=" * 75)
    print("FINAL CHRONOLOGICAL TEST EVALUATION")
    print("=" * 75)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(f"True Negatives : {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives : {tp}")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")
    print(report)

    print("\nSAVED FILES")
    print("-----------")
    print(REPORT_DIR / "final_test_metrics.json")
    print(REPORT_DIR / "final_test_predictions.csv")
    print(REPORT_DIR / "final_test_classification_report.txt")

    print("\nFINAL TEST EVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
