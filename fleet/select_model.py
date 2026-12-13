import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fleet.promotion import promotion_conditions


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "artifacts" / "reports"

INPUT_FILE = REPORT_DIR / "recall_constrained_comparison.csv"
OUTPUT_FILE = REPORT_DIR / "model_selection.json"

MINIMUM_RECALL = 0.70

REQUIRED_COLUMNS = {
    "model",
    "threshold",
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "tn",
    "fn",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--approve-initial",
        action="store_true",
        help="Explicitly approve an eligible initial champion."
    )
    args = parser.parse_args()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Recall-constrained comparison not found: {INPUT_FILE}"
        )

    comparison = pd.read_csv(INPUT_FILE)

    if comparison.empty:
        raise ValueError(
            "Recall-constrained comparison file is empty."
        )

    missing_columns = REQUIRED_COLUMNS - set(comparison.columns)

    if missing_columns:
        raise ValueError(
            "Comparison file is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if comparison["model"].isna().any():
        raise ValueError("Model names contain missing values.")

    if comparison["model"].duplicated().any():
        raise ValueError(
            "Comparison file contains duplicate model names."
        )

    numeric_columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
    ]

    for column in numeric_columns:
        comparison[column] = pd.to_numeric(
            comparison[column],
            errors="coerce",
        )

        values = comparison[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Column {column} contains missing or non-finite values."
            )

    # Validate threshold and metric ranges.
    if (
        (comparison["threshold"] < 0)
        | (comparison["threshold"] > 1)
    ).any():
        raise ValueError("Thresholds must be between 0 and 1.")

    for metric in ("precision", "recall", "f1"):
        if (
            (comparison[metric] < 0)
            | (comparison[metric] > 1)
        ).any():
            raise ValueError(
                f"{metric} values must be between 0 and 1."
            )

    # Confusion-matrix counts must be nonnegative integers.
    for column in ("tp", "fp", "tn", "fn"):
        if (
            (comparison[column] < 0)
            | (comparison[column] % 1 != 0)
        ).any():
            raise ValueError(
                f"{column} must contain nonnegative integer counts."
            )

        comparison[column] = comparison[column].astype(int)

    # Enforce the recall requirement independently.
    eligible = comparison[
        comparison["recall"] >= MINIMUM_RECALL - 1e-9
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "No model satisfies the minimum recall requirement "
            f"of {MINIMUM_RECALL:.2f}. No candidate can be selected."
        )

    # Explicitly maximize validation F1.
    # Precision and model name provide deterministic tie-breakers.
    eligible = eligible.sort_values(
        by=["f1", "precision", "model"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    candidate = eligible.iloc[0]

    selection = {
        "status": "preliminary_selection",
        "candidate_model": str(candidate["model"]),
        "selection_dataset": "validation",
        "selection_objective": (
            "maximize F1 subject to recall >= 0.70"
        ),
        "minimum_recall_requirement": MINIMUM_RECALL,
        "eligible_models": int(len(eligible)),
        "threshold": float(candidate["threshold"]),
        "precision": float(candidate["precision"]),
        "recall": float(candidate["recall"]),
        "f1": float(candidate["f1"]),
        "true_positives": int(candidate["tp"]),
        "false_positives": int(candidate["fp"]),
        "true_negatives": int(candidate["tn"]),
        "false_negatives": int(candidate["fn"]),
        "reason": [
            "Selected by highest validation F1 among models "
            "meeting the minimum recall requirement.",
            "Selection uses validation data only.",
            "The test dataset has not been used for model selection.",
        ],
        "test_data_used": False,
        "final_champion_confirmed": False,
    }


    # Apply the documented initial promotion rule.
    rules = yaml.safe_load(
        (PROJECT_DIR / "rules.yaml").read_text()
    )

    policy = rules["promotion"]
    baseline = policy["initial_baseline"]
    minimum_recall = float(policy["minimum_recall"])

    paired = pd.read_csv(
        REPORT_DIR / "paired_bootstrap_comparison.csv"
    )

    name = selection["candidate_model"]

    comparison = paired[
        (paired["model_a"] == baseline)
        & (paired["model_b"] == name)
        & (paired["metric"] == "f1")
    ]

    if len(comparison) != 1:
        raise ValueError("Expected one paired baseline comparison.")

    row = comparison.iloc[0]

    baseline_f1 = float(row["observed_model_a"])
    candidate_f1 = float(row["observed_model_b"])

    improvement = candidate_f1 - baseline_f1

    # Reverse baseline-minus-candidate confidence interval.
    lower = -float(row["ci_95_upper"])
    upper = -float(row["ci_95_lower"])

    if not np.isfinite(
        [baseline_f1, candidate_f1, lower, upper]
    ).all():
        raise ValueError("Invalid paired comparison metrics.")

    if not np.isclose(candidate_f1, selection["f1"]):
        raise ValueError("Candidate F1 does not match selection results.")

    conditions = promotion_conditions(
        selection["recall"], improvement, lower, upper, minimum_recall
    )
    conditions["baseline_f1_improved"] = conditions.pop("f1_improved")
    conditions["test_data_excluded"] = selection["test_data_used"] is False

    eligible = all(conditions.values())

    selection["promotion_evidence"] = {
        "comparison_model": baseline,
        "baseline_f1": baseline_f1,
        "candidate_f1": candidate_f1,
        "f1_improvement": improvement,
        "confidence_interval_95": [lower, upper],
        "conditions": conditions,
        "promotion_eligible": eligible,
        "recommended_decision": (
            "promote_initial_candidate"
            if eligible else "retain_baseline"
        ),
        "human_approval_required": True,
        "historical_precommit_verified": False
    }

    selection["status"] = (
        "promotion_eligible_pending_approval"
        if eligible else "promotion_rejected"
    )


    if args.approve_initial:
        if not eligible:
            raise RuntimeError(
                "Promotion denied: candidate failed the promotion rule."
            )

        selection["status"] = "initial_champion_approved"
        selection["final_champion_confirmed"] = True
        selection["champion_model"] = selection["candidate_model"]

        selection["approval"] = {
            "approved": True,
            "method": "explicit_operator_cli_approval",
            "decision": "promote_initial_candidate"
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w") as file:
        json.dump(selection, file, indent=4)

    print("=" * 70)
    print("PRELIMINARY MODEL SELECTION")
    print("=" * 70)
    print(json.dumps(selection, indent=4))
    print(f"\nSaved: {OUTPUT_FILE}")
    print("\nPRELIMINARY MODEL SELECTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
