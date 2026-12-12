from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports"

PREDICTIONS_FILE = REPORTS / "validation_predictions.csv"
THRESHOLDS_FILE = REPORTS / "recall_constrained_comparison.csv"

OUTPUT_CSV = REPORTS / "paired_bootstrap_comparison.csv"
OUTPUT_JSON = REPORTS / "paired_bootstrap_metadata.json"

RANDOM_STATE = 42
BOOTSTRAP_REPLICATES = 2000
MINIMUM_VALID_REPLICATES = 100
MINIMUM_RECALL = 0.70

TARGET = "target_unplanned_repair_14d"

PROBABILITY_COLUMNS = {
    "dummy_baseline": "dummy_baseline_probability",
    "logistic_regression": "logistic_regression_probability",
    "random_forest": "random_forest_probability",
    "hist_gradient_boosting": "hist_gradient_boosting_probability",
}

EXPECTED_THRESHOLD_MODELS = {
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
}


def calculate_metrics(y_true, probabilities, threshold):
    """Calculate AP and threshold-based F1."""
    predictions = (probabilities >= threshold).astype(int)

    return {
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
    }


def validate_inputs(predictions, thresholds):
    """Validate validation predictions and selected thresholds."""

    required_prediction_columns = {
        "vehicle_id",
        TARGET,
        *PROBABILITY_COLUMNS.values(),
    }

    missing = required_prediction_columns - set(predictions.columns)

    if missing:
        raise ValueError(
            "Validation predictions are missing columns: "
            f"{sorted(missing)}"
        )

    if predictions.empty:
        raise ValueError("Validation predictions file is empty.")

    if predictions["vehicle_id"].isna().any():
        raise ValueError("vehicle_id contains missing values.")

    if predictions[TARGET].isna().any():
        raise ValueError("Validation target contains missing values.")

    target_values = set(predictions[TARGET].unique())

    if not target_values.issubset({0, 1}):
        raise ValueError("Target must contain only binary values 0 and 1.")

    if len(target_values) != 2:
        raise ValueError(
            "Validation data must contain both target classes."
        )

    if predictions["vehicle_id"].nunique() < 2:
        raise ValueError(
            "At least two vehicles are required for cluster bootstrap."
        )

    for model, column in PROBABILITY_COLUMNS.items():
        numeric_values = pd.to_numeric(
            predictions[column],
            errors="coerce",
        )

        values = numeric_values.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing or non-finite probability values in {column}."
            )

        if ((values < 0) | (values > 1)).any():
            raise ValueError(
                f"Probabilities outside [0, 1] in {column}."
            )

        predictions[column] = values

    required_threshold_columns = {
        "model",
        "threshold",
        "recall",
    }

    missing_threshold_columns = (
        required_threshold_columns - set(thresholds.columns)
    )

    if missing_threshold_columns:
        raise ValueError(
            "Threshold comparison file is missing columns: "
            f"{sorted(missing_threshold_columns)}"
        )

    if thresholds.empty:
        raise ValueError("Threshold comparison file is empty.")

    if thresholds["model"].isna().any():
        raise ValueError("Threshold model names contain missing values.")

    if thresholds["model"].duplicated().any():
        raise ValueError(
            "Threshold comparison contains duplicate model names."
        )

    actual_threshold_models = set(thresholds["model"])

    if actual_threshold_models != EXPECTED_THRESHOLD_MODELS:
        raise ValueError(
            "Threshold models do not match the expected models. "
            f"Expected: {sorted(EXPECTED_THRESHOLD_MODELS)}; "
            f"found: {sorted(actual_threshold_models)}"
        )

    thresholds["threshold"] = pd.to_numeric(
        thresholds["threshold"],
        errors="coerce",
    )

    thresholds["recall"] = pd.to_numeric(
        thresholds["recall"],
        errors="coerce",
    )

    threshold_values = thresholds["threshold"].to_numpy(dtype=float)
    recall_values = thresholds["recall"].to_numpy(dtype=float)

    if not np.isfinite(threshold_values).all():
        raise ValueError("Thresholds contain missing or non-finite values.")

    if ((threshold_values < 0) | (threshold_values > 1)).any():
        raise ValueError("Thresholds must be between 0 and 1.")

    if not np.isfinite(recall_values).all():
        raise ValueError("Threshold recall values are invalid.")

    if (
        (recall_values < MINIMUM_RECALL - 1e-9)
        | (recall_values > 1)
    ).any():
        raise ValueError(
            "A selected threshold does not satisfy the minimum "
            f"recall requirement of {MINIMUM_RECALL:.2f}."
        )


def paired_bootstrap_metrics(
    y, vehicle_ids, probabilities, threshold_map,
    replicates=BOOTSTRAP_REPLICATES,
    random_state=RANDOM_STATE,
    minimum_valid_replicates=MINIMUM_VALID_REPLICATES,
):
    """Compare models using shared vehicle-cluster resamples."""
    model_names = list(probabilities)
    # Build vehicle-level row-index groups.
    unique_vehicles = pd.unique(vehicle_ids)

    vehicle_indices = {
        vehicle: np.flatnonzero(vehicle_ids == vehicle)
        for vehicle in unique_vehicles
    }

    rng = np.random.default_rng(random_state)

    # Store results for each valid bootstrap replicate.
    bootstrap_results = {
        model: {
            "average_precision": [],
            "f1": [],
        }
        for model in model_names
    }

    valid_replicates = 0
    skipped_replicates = 0

    print("=" * 70)
    print("PAIRED VEHICLE-CLUSTER BOOTSTRAP")
    print("=" * 70)

    for replicate in range(replicates):
        sampled_vehicles = rng.choice(
            unique_vehicles,
            size=len(unique_vehicles),
            replace=True,
        )

        sampled_indices = np.concatenate([
            vehicle_indices[vehicle]
            for vehicle in sampled_vehicles
        ])

        y_sample = y[sampled_indices]

        # AP requires both target classes.
        if np.unique(y_sample).size < 2:
            skipped_replicates += 1
            continue

        # Use exactly the same sampled vehicles for every model.
        replicate_metrics = {}

        for model in model_names:
            replicate_metrics[model] = calculate_metrics(
                y_sample,
                probabilities[model][sampled_indices],
                threshold_map[model],
            )

        for model in model_names:
            for metric in ("average_precision", "f1"):
                bootstrap_results[model][metric].append(
                    replicate_metrics[model][metric]
                )

        valid_replicates += 1

    if valid_replicates < minimum_valid_replicates:
        raise RuntimeError(
            "Insufficient valid paired bootstrap replicates: "
            f"{valid_replicates}. Required: "
            f"{minimum_valid_replicates}."
        )


    return bootstrap_results, valid_replicates, skipped_replicates


def main():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Validation predictions not found: {PREDICTIONS_FILE}"
        )

    if not THRESHOLDS_FILE.exists():
        raise FileNotFoundError(
            f"Recall-constrained thresholds not found: {THRESHOLDS_FILE}"
        )

    REPORTS.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTIONS_FILE)
    thresholds = pd.read_csv(THRESHOLDS_FILE)

    validate_inputs(predictions, thresholds)

    threshold_map = {"dummy_baseline": 0.5}

    for row in thresholds.itertuples(index=False):
        threshold_map[row.model] = float(row.threshold)

    y = predictions[TARGET].to_numpy(dtype=int)
    vehicle_ids = predictions["vehicle_id"].to_numpy()

    model_names = list(PROBABILITY_COLUMNS)

    probabilities = {
        model: predictions[column].to_numpy(dtype=float)
        for model, column in PROBABILITY_COLUMNS.items()
    }

    unique_vehicles = predictions["vehicle_id"].unique()

    # Calculate observed validation metrics.
    observed = {}

    for model in model_names:
        observed[model] = calculate_metrics(
            y,
            probabilities[model],
            threshold_map[model],
        )

    bootstrap_results, valid_replicates, skipped_replicates = (
        paired_bootstrap_metrics(
            y, vehicle_ids, probabilities, threshold_map
        )
    )

    # Compare every pair of models using paired bootstrap differences.
    comparison_rows = []

    for i, model_a in enumerate(model_names):
        for model_b in model_names[i + 1:]:
            for metric in ("average_precision", "f1"):
                values_a = np.asarray(
                    bootstrap_results[model_a][metric],
                    dtype=float,
                )

                values_b = np.asarray(
                    bootstrap_results[model_b][metric],
                    dtype=float,
                )

                if (
                    len(values_a) != valid_replicates
                    or len(values_b) != valid_replicates
                ):
                    raise RuntimeError(
                        "Paired bootstrap result counts do not match."
                    )

                differences = values_a - values_b

                lower, upper = np.percentile(
                    differences,
                    [2.5, 97.5],
                )

                comparison_rows.append({
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "observed_model_a": observed[model_a][metric],
                    "observed_model_b": observed[model_b][metric],
                    "observed_difference_a_minus_b": (
                        observed[model_a][metric]
                        - observed[model_b][metric]
                    ),
                    "bootstrap_mean_difference": float(
                        np.mean(differences)
                    ),
                    "ci_95_lower": float(lower),
                    "ci_95_upper": float(upper),
                    "bootstrap_probability_a_better": float(
                        np.mean(differences > 0)
                    ),
                    "valid_replicates": int(valid_replicates),
                })

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUTPUT_CSV, index=False)

    metadata = {
        "status": "success",
        "comparison_method": "paired_vehicle_cluster_bootstrap",
        "bootstrap_replicates_requested": BOOTSTRAP_REPLICATES,
        "bootstrap_replicates_valid": int(valid_replicates),
        "bootstrap_replicates_skipped": int(skipped_replicates),
        "minimum_valid_replicates_required": MINIMUM_VALID_REPLICATES,
        "random_state": RANDOM_STATE,
        "validation_rows": int(len(predictions)),
        "unique_vehicles": int(len(unique_vehicles)),
        "target_positive_rate": float(np.mean(y)),
        "thresholds": threshold_map,
        "minimum_recall_requirement": MINIMUM_RECALL,
        "observed_validation_metrics": observed,
        "test_data_used": False,
        "same_vehicle_resamples_for_all_models": True,
        "confidence_interval": "percentile 95 percent",
        "limitations": [
            "Bootstrap resamples vehicles as clusters.",
            "Shared time-related shocks are not fully modeled.",
            "Thresholds were selected on the same validation dataset.",
            "Results are validation comparisons, not independent test confirmation.",
            "Confidence intervals do not account for threshold-selection uncertainty.",
        ],
    }

    OUTPUT_JSON.write_text(
        json.dumps(metadata, indent=4) + "\n"
    )

    print(f"Validation rows: {len(predictions)}")
    print(f"Unique vehicles: {len(unique_vehicles)}")
    print(f"Requested bootstrap replicates: {BOOTSTRAP_REPLICATES}")
    print(f"Valid bootstrap replicates: {valid_replicates}")
    print(f"Skipped bootstrap replicates: {skipped_replicates}")

    print("\nObserved validation metrics:")

    for model, metrics in observed.items():
        print(
            f"{model}: "
            f"AP={metrics['average_precision']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"threshold={threshold_map[model]:.4f}"
        )

    print("\nPaired bootstrap comparisons:")
    print(comparison.to_string(index=False))

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_JSON}")
    print("\nPAIRED MODEL COMPARISON COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
