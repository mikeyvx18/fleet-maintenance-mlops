import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    confusion_matrix,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "artifacts" / "reports"

PREDICTIONS_FILE = REPORT_DIR / "validation_predictions.csv"

TARGET = "target_unplanned_repair_14d"
MINIMUM_RECALL = 0.70

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
]


def confusion_counts(y_true, probabilities, threshold):
    """Return confusion-matrix counts at a specified threshold."""
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def optimize_thresholds(y_true, probabilities, model_name, minimum_recall=MINIMUM_RECALL):
    """Optimize F1 with a minimum recall constraint."""
    precision_values, recall_values, thresholds = (
        precision_recall_curve(y_true, probabilities)
    )

    # Precision and recall contain one extra endpoint.
    precision_values = precision_values[:-1]
    recall_values = recall_values[:-1]

    if len(thresholds) == 0:
        raise ValueError(
            f"No thresholds were generated for {model_name}."
        )

    f1_values = (
        2 * precision_values * recall_values
        / (precision_values + recall_values + 1e-12)
    )

    # Best unconstrained F1 threshold.
    best_f1_index = int(np.argmax(f1_values))
    best_f1_threshold = float(thresholds[best_f1_index])

    # Best F1 threshold among those meeting minimum recall.
    eligible = np.where(
        recall_values >= minimum_recall
    )[0]

    if len(eligible) == 0:
        raise RuntimeError(
            f"{model_name} did not achieve the required "
            f"recall of {minimum_recall:.2f} at any threshold."
        )

    best_recall_index = int(
        eligible[np.argmax(f1_values[eligible])]
    )

    recall_threshold = float(thresholds[best_recall_index])
    return (precision_values, recall_values, thresholds, f1_values, best_f1_index, best_f1_threshold, best_recall_index, recall_threshold)


def main():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Validation predictions not found: {PREDICTIONS_FILE}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PREDICTIONS_FILE)

    if df.empty:
        raise ValueError("Validation predictions file is empty.")

    required_columns = [TARGET] + [
        f"{model_name}_probability"
        for model_name in MODEL_NAMES
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary values 0 and 1.")

    y_true = df[TARGET].astype(int)

    if y_true.nunique() != 2:
        raise ValueError(
            "Validation data must contain both target classes."
        )

    all_results = []
    best_results = []
    recall_constrained_results = []

    print("=" * 70)
    print("VALIDATION THRESHOLD OPTIMIZATION")
    print("=" * 70)

    for model_name in MODEL_NAMES:
        probability_column = f"{model_name}_probability"

        probabilities = pd.to_numeric(
            df[probability_column],
            errors="coerce",
        ).to_numpy(dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"{probability_column} contains missing or non-finite values."
            )

        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError(
                f"{probability_column} contains values outside [0, 1]."
            )

        (precision_values, recall_values, thresholds, f1_values, best_f1_index, best_f1_threshold, best_recall_index, recall_threshold) = optimize_thresholds(
            y_true, probabilities, model_name
        )

        # Save every evaluated threshold.
        for index, threshold in enumerate(thresholds):
            all_results.append({
                "model": model_name,
                "threshold": float(threshold),
                "precision": float(precision_values[index]),
                "recall": float(recall_values[index]),
                "f1": float(f1_values[index]),
            })

        # Confusion matrix at unconstrained best-F1 threshold.
        best_counts = confusion_counts(
            y_true,
            probabilities,
            best_f1_threshold,
        )

        best_results.append({
            "model": model_name,
            "best_f1_threshold": best_f1_threshold,
            "precision": float(precision_values[best_f1_index]),
            "recall": float(recall_values[best_f1_index]),
            "f1": float(f1_values[best_f1_index]),
            **best_counts,
            "recall_70_threshold": recall_threshold,
            "recall_70_constraint_met": True,
            "recall_70_precision": float(
                precision_values[best_recall_index]
            ),
            "recall_70_recall": float(
                recall_values[best_recall_index]
            ),
            "recall_70_f1": float(
                f1_values[best_recall_index]
            ),
        })

        # Confusion matrix at the recall-constrained threshold.
        constrained_counts = confusion_counts(
            y_true,
            probabilities,
            recall_threshold,
        )

        recall_constrained_results.append({
            "model": model_name,
            "threshold": recall_threshold,
            "precision": float(
                precision_values[best_recall_index]
            ),
            "recall": float(
                recall_values[best_recall_index]
            ),
            "f1": float(
                f1_values[best_recall_index]
            ),
            **constrained_counts,
        })

        print(f"\nMODEL: {model_name}")
        print(
            f"Best F1 threshold: {best_f1_threshold:.6f}"
        )
        print(
            f"Best F1: {f1_values[best_f1_index]:.4f}"
        )
        print(
            f"Best F1 confusion matrix: "
            f"TN={best_counts['tn']}, "
            f"FP={best_counts['fp']}, "
            f"FN={best_counts['fn']}, "
            f"TP={best_counts['tp']}"
        )
        print(
            f"Best threshold with recall >= 70%: "
            f"{recall_threshold:.6f}"
        )
        print(
            f"Constrained precision: "
            f"{precision_values[best_recall_index]:.4f}"
        )
        print(
            f"Constrained recall: "
            f"{recall_values[best_recall_index]:.4f}"
        )
        print(
            f"Constrained F1: "
            f"{f1_values[best_recall_index]:.4f}"
        )
        print(
            f"Constrained confusion matrix: "
            f"TN={constrained_counts['tn']}, "
            f"FP={constrained_counts['fp']}, "
            f"FN={constrained_counts['fn']}, "
            f"TP={constrained_counts['tp']}"
        )

    # Build result tables.
    threshold_df = pd.DataFrame(all_results)
    best_df = pd.DataFrame(best_results)
    recall_constrained_df = pd.DataFrame(
        recall_constrained_results
    )

    # Save all evaluated thresholds.
    threshold_df.to_csv(
        REPORT_DIR / "threshold_analysis_all.csv",
        index=False,
    )

    # Save unconstrained and constrained threshold summaries.
    best_df.to_csv(
        REPORT_DIR / "threshold_analysis_best.csv",
        index=False,
    )

    # This file is consumed by paired_model_comparison.py
    recall_constrained_df.to_csv(
        REPORT_DIR / "recall_constrained_comparison.csv",
        index=False,
    )

    metadata = {
        "status": "success",
        "data_used": "validation",
        "test_data_used": False,
        "selection_method": (
            "maximum_validation_f1_with_minimum_recall_constraint"
        ),
        "minimum_recall": MINIMUM_RECALL,
        "models_analyzed": MODEL_NAMES,
        "validation_rows": int(len(df)),
        "positive_validation_rows": int(y_true.sum()),
        "negative_validation_rows": int((y_true == 0).sum()),
        "outputs": [
            "threshold_analysis_all.csv",
            "threshold_analysis_best.csv",
            "recall_constrained_comparison.csv",
        ],
    }

    with open(
        REPORT_DIR / "threshold_analysis_metadata.json",
        "w",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 70)
    print("BEST VALIDATION THRESHOLDS")
    print("=" * 70)
    print(best_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("RECALL-CONSTRAINED VALIDATION COMPARISON")
    print("=" * 70)
    print(recall_constrained_df.to_string(index=False))

    print("\nSaved: threshold_analysis_all.csv")
    print("Saved: threshold_analysis_best.csv")
    print("Saved: recall_constrained_comparison.csv")
    print("Saved: threshold_analysis_metadata.json")

    print("\nTHRESHOLD ANALYSIS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
