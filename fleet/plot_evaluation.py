import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.calibration import calibration_curve


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "artifacts" / "reports"
PLOT_DIR = REPORT_DIR / "figures"

PREDICTIONS_FILE = REPORT_DIR / "final_test_predictions.csv"
METRICS_FILE = REPORT_DIR / "final_test_metrics.json"

EXPECTED_MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r") as file:
        return json.load(file)


def main():

    # --------------------------------------------------
    # LOAD FINAL TEST EVALUATION RESULTS
    # --------------------------------------------------

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Test predictions not found: {PREDICTIONS_FILE}"
        )

    metrics = load_json(METRICS_FILE)
    df = pd.read_csv(PREDICTIONS_FILE)

    required_columns = {
        "date",
        "vehicle_id",
        "actual_target",
        "predicted_probability",
        "predicted_target",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Prediction file is missing columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Final test prediction file is empty.")

    model_name = metrics.get("model")

    if model_name not in EXPECTED_MODEL_NAMES:
        raise ValueError(
            f"Unknown model name in final test metrics: {model_name}"
        )

    display_model_name = EXPECTED_MODEL_NAMES[model_name]

    threshold = float(
        metrics["threshold_selected_on_validation"]
    )

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold in final test metrics.")

    if metrics.get("evaluation_dataset") != "chronological_test":
        raise ValueError(
            "Metrics do not identify the chronological test dataset."
        )

    if metrics.get("test_data_used_for_model_selection") is not False:
        raise ValueError(
            "Test data must not be used for model selection."
        )

    # --------------------------------------------------
    # VALIDATE SAVED PREDICTIONS
    # --------------------------------------------------

    y_true = pd.to_numeric(
        df["actual_target"],
        errors="coerce",
    ).to_numpy(dtype=float)

    y_pred = pd.to_numeric(
        df["predicted_target"],
        errors="coerce",
    ).to_numpy(dtype=float)

    y_prob = pd.to_numeric(
        df["predicted_probability"],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.isfinite(y_true).all():
        raise ValueError("Actual targets contain invalid values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predicted targets contain invalid values.")

    if not np.isfinite(y_prob).all():
        raise ValueError("Predicted probabilities contain invalid values.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Actual targets must be binary.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predicted targets must be binary.")

    if not np.isin(y_prob, [0, 1]).all() and (
        (y_prob < 0) | (y_prob > 1)
    ).any():
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Both actual target classes must be present.")

    expected_predictions = (y_prob >= threshold).astype(int)

    if not np.array_equal(
        y_pred.astype(int),
        expected_predictions,
    ):
        raise ValueError(
            "Saved predicted classes do not match the recorded threshold."
        )

    if len(df) != int(metrics["test_rows"]):
        raise ValueError(
            "Prediction row count does not match final test metrics."
        )

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    # Verify that metrics and saved predictions describe the same result.
    saved_cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    saved_tn, saved_fp, saved_fn, saved_tp = saved_cm.ravel()

    for key, actual in (
        ("true_negatives", saved_tn),
        ("false_positives", saved_fp),
        ("false_negatives", saved_fn),
        ("true_positives", saved_tp),
    ):
        if int(metrics[key]) != int(actual):
            raise ValueError(
                f"Confusion-matrix value {key} does not match saved metrics."
            )

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. CONFUSION MATRIX
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=saved_cm,
        display_labels=["No Repair", "Unplanned Repair"],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title(
        f"{display_model_name} - Confusion Matrix"
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=300,
    )
    plt.close(fig)

    # --------------------------------------------------
    # 2. ROC CURVE
    # --------------------------------------------------

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        label=f"{display_model_name} (AUC = {roc_auc:.3f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier",
    )

    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "roc_curve.png",
        dpi=300,
    )
    plt.close(fig)

    # --------------------------------------------------
    # 3. PRECISION-RECALL CURVE
    # --------------------------------------------------

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_prob,
    )

    average_precision = average_precision_score(
        y_true,
        y_prob,
    )

    prevalence = y_true.mean()

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        recall,
        precision,
        label=(
            f"{display_model_name} "
            f"(AP = {average_precision:.3f})"
        ),
    )

    ax.axhline(
        prevalence,
        linestyle="--",
        label=f"Positive prevalence = {prevalence:.3f}",
    )

    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "precision_recall_curve.png",
        dpi=300,
    )
    plt.close(fig)

    # --------------------------------------------------
    # 4. PROBABILITY CALIBRATION CURVE
    # --------------------------------------------------

    fraction_positive, mean_predicted = calibration_curve(
        y_true,
        y_prob,
        n_bins=10,
        strategy="quantile",
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=display_model_name,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration",
    )

    ax.set_title("Probability Calibration Curve")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Fraction")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "calibration_curve.png",
        dpi=300,
    )
    plt.close(fig)

    # --------------------------------------------------
    # 5. PREDICTED PROBABILITY DISTRIBUTION
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.hist(
        y_prob[y_true == 0],
        bins=30,
        alpha=0.6,
        label="Actual: No Repair",
    )

    ax.hist(
        y_prob[y_true == 1],
        bins=30,
        alpha=0.6,
        label="Actual: Unplanned Repair",
    )

    ax.axvline(
        threshold,
        linestyle="--",
        label=f"Validation-selected threshold = {threshold:.3f}",
    )

    ax.set_title("Predicted Risk Probability Distribution")
    ax.set_xlabel("Predicted Probability of Unplanned Repair")
    ax.set_ylabel("Number of Observations")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "probability_distribution.png",
        dpi=300,
    )
    plt.close(fig)

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("=" * 70)
    print("FINAL TEST EVALUATION VISUALIZATIONS")
    print("=" * 70)

    print("Selected model:", display_model_name)

    for path in sorted(PLOT_DIR.glob("*.png")):
        print(
            f"Created: {path.name} "
            f"({path.stat().st_size:,} bytes)"
        )

    print("\nTest observations:", len(df))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Average precision:", round(average_precision, 4))
    print("Positive prevalence:", round(prevalence, 4))
    print("Validation-selected threshold:", threshold)

    print("\nALL FIVE VISUALIZATIONS GENERATED SUCCESSFULLY")


if __name__ == "__main__":
    main()
