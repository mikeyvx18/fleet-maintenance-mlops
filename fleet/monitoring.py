import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp
from sklearn.metrics import recall_score

from fleet.train_models import build_models, TARGET
from fleet.tune_thresholds import optimize_thresholds
from fleet.paired_model_comparison import (
    paired_bootstrap_metrics,
    calculate_metrics,
)

from fleet.api import FEATURES, model, DECISION_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]

REFERENCE = ROOT / "artifacts/splits/train.csv"
OUTPUT = ROOT / "artifacts/reports/monitoring_summary.json"

RULES = yaml.safe_load(
    (ROOT / "rules.yaml").read_text()
)

MONITORING_RULES = RULES["monitoring"]

DRIFT_LIMIT = float(
    MONITORING_RULES["ks_drift_threshold"]
)
MISSING_LIMIT = float(
    MONITORING_RULES["missing_rate_increase_threshold"]
)
ALERT_RATE_LIMIT = float(
    MONITORING_RULES["prediction_alert_rate_change_threshold"]
)


def load_features(path):
    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError("Monitoring dataset is empty.")

    return frame[FEATURES].apply(pd.to_numeric)


def compare_features(reference, current, predictor=None, threshold=None):
    predictor = model if predictor is None else predictor
    threshold = DECISION_THRESHOLD if threshold is None else threshold

    alerts = []
    feature_results = {}

    for feature in FEATURES:
        ref = reference[feature]
        cur = current[feature]

        ref_missing = float(ref.isna().mean())
        cur_missing = float(cur.isna().mean())

        if ref.dropna().empty or cur.dropna().empty:
            drift = None
            alerts.append(f"Insufficient data: {feature}")
        else:
            drift = float(
                ks_2samp(ref.dropna(), cur.dropna()).statistic
            )

            if drift >= DRIFT_LIMIT:
                alerts.append(f"Feature drift: {feature}")

        if cur_missing - ref_missing >= MISSING_LIMIT:
            alerts.append(f"Missing-value increase: {feature}")

        feature_results[feature] = {
            "ks_statistic": drift,
            "reference_missing_rate": ref_missing,
            "current_missing_rate": cur_missing
        }

    ref_probs = predictor.predict_proba(reference)[:, 1]
    cur_probs = predictor.predict_proba(current)[:, 1]

    ref_rate = float(
        (ref_probs >= threshold).mean()
    )
    cur_rate = float(
        (cur_probs >= threshold).mean()
    )

    if abs(cur_rate - ref_rate) >= ALERT_RATE_LIMIT:
        alerts.append("Maintenance alert rate changed")

    report = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "features_monitored": len(FEATURES),
        "decision_threshold": threshold,
        "reference_alert_rate": ref_rate,
        "current_alert_rate": cur_rate,
        "feature_monitoring": feature_results,
        "alerts": alerts,
        "alert_thresholds": MONITORING_RULES,
        "recommended_decision": (
            RULES["decisions"]["drift_detected"]
            if alerts else RULES["decisions"]["no_alerts"]
        ),
        "automatic_promotion": False,
        "historical_precommit_verified": False,
        "status": "review_required" if alerts else "normal"
    }


    return report



def compare_challengers():
    reports = OUTPUT.parent

    selection = json.loads(
        (reports / "model_selection.json").read_text()
    )

    if not selection["final_champion_confirmed"]:
        raise RuntimeError("Champion approval required.")

    champion = selection["champion_model"]

    paired = pd.read_csv(
        reports / "paired_bootstrap_comparison.csv"
    )

    metrics = pd.read_csv(
        reports / "recall_constrained_comparison.csv"
    )

    results = []

    for _, candidate in metrics.iterrows():
        name = candidate["model"]

        if name in [champion, "dummy_baseline"]:
            continue

        comparison = paired[
            (paired["metric"] == "f1")
            & (
                ((paired["model_a"] == name)
                 & (paired["model_b"] == champion))
                |
                ((paired["model_b"] == name)
                 & (paired["model_a"] == champion))
            )
        ]

        if len(comparison) != 1:
            raise ValueError("Invalid paired comparison.")

        row = comparison.iloc[0]

        if row["model_a"] == name:
            difference = float(
                row["observed_difference_a_minus_b"]
            )
            lower = float(row["ci_95_lower"])
            upper = float(row["ci_95_upper"])
        else:
            difference = -float(
                row["observed_difference_a_minus_b"]
            )
            lower = -float(row["ci_95_upper"])
            upper = -float(row["ci_95_lower"])

        recall = float(candidate["recall"])

        conditions = {
            "minimum_recall_met":
                recall >= RULES["promotion"]["minimum_recall"],
            "f1_improved": difference > 0,
            "positive_confidence_interval": lower > 0
        }

        eligible = all(conditions.values())

        results.append({
            "champion": champion,
            "challenger": name,
            "challenger_recall": recall,
            "f1_improvement": difference,
            "confidence_interval_95": [lower, upper],
            "conditions": conditions,
            "promotion_eligible": eligible,
            "decision": (
                "pending_human_approval"
                if eligible else "retain_champion"
            )
        })

    (reports / "challenger_comparison.json").write_text(
        json.dumps({
            "evaluation_dataset": "validation",
            "analysis_type": "retrospective_comparison",
            "new_monthly_retraining_performed": False,
            "historical_precommit_verified": False,
            "results": results
        }, indent=4)
    )

    print("CHALLENGER COMPARISON COMPLETED")
    return results



def historical_partitions(dataset, as_of):
    """Use only labels fully matured before the simulated date."""

    horizon = pd.Timedelta(
        days=RULES["prediction"]["horizon_days"]
    )

    calibration_end = as_of - horizon
    calibration_start = calibration_end - pd.Timedelta(days=30)
    training_end = calibration_start - horizon

    training = dataset.loc[
        dataset["date"] < training_end
    ].copy()

    calibration = dataset.loc[
        (dataset["date"] >= calibration_start)
        & (dataset["date"] < calibration_end)
    ].copy()

    for partition in (training, calibration):
        if partition.empty or partition[TARGET].nunique() != 2:
            raise ValueError("Insufficient historical labeled data.")

    assert training["date"].max() + horizon < calibration["date"].min()
    assert calibration["date"].max() + horizon < as_of

    return training, calibration


def fit_replay_model(dataset, as_of, name):
    training, calibration = historical_partitions(dataset, as_of)

    predictor = build_models()[name]
    predictor.fit(training[FEATURES], training[TARGET])

    probabilities = predictor.predict_proba(
        calibration[FEATURES]
    )[:, 1]

    threshold = optimize_thresholds(
        calibration[TARGET],
        probabilities,
        name,
        RULES["promotion"]["minimum_recall"]
    )[-1]

    metadata = {
        "model": name,
        "as_of": str(as_of.date()),
        "training_rows": len(training),
        "training_start": str(training["date"].min().date()),
        "training_end": str(training["date"].max().date()),
        "calibration_rows": len(calibration),
        "calibration_start": str(calibration["date"].min().date()),
        "calibration_end": str(calibration["date"].max().date()),
        "threshold": float(threshold)
    }

    return predictor, float(threshold), metadata


def monitor_monthly():
    validation_challengers = compare_challengers()

    dataset = pd.read_csv(
        ROOT / "artifacts/processed/features_dataset.csv",
        parse_dates=["date"]
    ).sort_values(["date", "vehicle_id"])

    horizon = pd.Timedelta(
        days=RULES["prediction"]["horizon_days"]
    )

    initial_date = pd.Timestamp("2025-07-01")

    champion, champion_threshold, champion_metadata = (
        fit_replay_model(
            dataset, initial_date, "logistic_regression"
        )
    )

    initial_training, _ = historical_partitions(
        dataset, initial_date
    )

    reference = initial_training[FEATURES]

    reports = {}

    for month in pd.period_range(
        "2025-07", "2025-12", freq="M"
    ):
        batch_start = month.start_time
        next_month = (month + 1).start_time

        current = dataset.loc[
            (dataset["date"] >= batch_start)
            & (dataset["date"] < next_month)
        ].copy()

        if current.empty:
            raise ValueError(f"Missing monthly data: {month}")

        report = compare_features(
            reference,
            current[FEATURES],
            champion,
            champion_threshold
        )

        # Only evaluate outcomes mature by the end of the batch.
        evaluation = current.loc[
            current["date"] + horizon < next_month
        ].copy()

        report["batch"] = str(month)
        report["evaluation_rows"] = len(evaluation)
        report["label_cutoff"] = str(
            (next_month - horizon).date()
        )
        report["decision"] = "wait"
        report["promotion_decision"] = "retain_champion"

        if not report["alerts"]:
            report["decision_reason"] = "No drift thresholds exceeded."

        elif evaluation.empty or evaluation[TARGET].nunique() != 2:
            report["decision_reason"] = (
                "Drift detected, but insufficient mature labels."
            )

        else:
            candidate, candidate_threshold, candidate_metadata = (
                fit_replay_model(
                    dataset,
                    batch_start,
                    "hist_gradient_boosting"
                )
            )

            y = evaluation[TARGET].to_numpy(dtype=int)
            vehicles = evaluation["vehicle_id"].to_numpy()

            probabilities = {
                "champion": champion.predict_proba(
                    evaluation[FEATURES]
                )[:, 1],
                "challenger": candidate.predict_proba(
                    evaluation[FEATURES]
                )[:, 1]
            }

            thresholds = {
                "champion": champion_threshold,
                "challenger": candidate_threshold
            }

            metrics = {
                name: calculate_metrics(
                    y, values, thresholds[name]
                )
                for name, values in probabilities.items()
            }

            candidate_recall = float(recall_score(
                y,
                probabilities["challenger"] >= candidate_threshold,
                zero_division=0
            ))

            bootstrap, valid, skipped = paired_bootstrap_metrics(
                y,
                vehicles,
                probabilities,
                thresholds,
                replicates=RULES["paired_comparison"]["replicates"],
                random_state=RULES["paired_comparison"]["random_state"]
            )

            differences = (
                np.asarray(bootstrap["challenger"]["f1"])
                - np.asarray(bootstrap["champion"]["f1"])
            )

            confidence = RULES["paired_comparison"]["confidence_level"]
            tail = (1 - confidence) * 50

            lower, upper = np.percentile(
                differences, [tail, 100 - tail]
            )

            improvement = (
                metrics["challenger"]["f1"]
                - metrics["champion"]["f1"]
            )

            conditions = {
                "minimum_recall_met": bool(
                    candidate_recall >= RULES["promotion"]["minimum_recall"]
                ),
                "f1_improved": bool(improvement > 0),
                "positive_confidence_interval": bool(lower > 0)
            }

            eligible = all(conditions.values())

            report["candidate_training"] = candidate_metadata
            report["model_comparison"] = {
                "champion_metrics": metrics["champion"],
                "challenger_metrics": metrics["challenger"],
                "challenger_recall": candidate_recall,
                "f1_improvement": float(improvement),
                "confidence_interval_95": [
                    float(lower), float(upper)
                ],
                "valid_bootstrap_replicates": valid,
                "skipped_bootstrap_replicates": skipped,
                "conditions": conditions,
                "promotion_eligible": eligible
            }

            report["decision"] = "retrain"
            report["promotion_decision"] = (
                "pending_human_approval"
                if eligible else "retain_champion"
            )

            report["decision_reason"] = (
                "Drift triggered challenger training and paired evaluation. "
                + (
                    "Promotion requires human approval."
                    if eligible else
                    "Challenger failed the promotion gate."
                )
            )

        reports[str(month)] = report

        print(
            f"{month}: {len(current)} rows | "
            f"{len(report['alerts'])} alerts | "
            f"{report['decision']} | "
            f"{report['promotion_decision']}"
        )

    output = OUTPUT.parent / "monthly_monitoring.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(json.dumps({
        "analysis_type": "chronological_retrospective_replay",
        "initial_replay_champion": champion_metadata,
        "reference_period": "Initial historical training partition",
        "historical_precommit_verified": False,
        "automatic_promotion": False,
        "deployment_modified": False,
        "limitation": (
            "Retrospective simulation using the fully ingested dataset. "
            "Training and calibration labels respect simulated date cutoffs. "
            "Only label-eligible features are monitored. "
            "Preprocessing and model choices were developed retrospectively. "
            "No live historical deployment or independent prospective "
            "validation is claimed."
        ),
        "original_validation_challenger_comparison": validation_challengers,
        "months": reports
    }, indent=4) + "\n")

    print("CHRONOLOGICAL MONTHLY MONITORING COMPLETED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch",
        type=Path,
        default=ROOT / "artifacts/splits/test.csv"
    )

    parser.add_argument(
        "--monthly",
        action="store_true"
    )

    args = parser.parse_args()

    if args.monthly:
        monitor_monthly()
        return

    reference = load_features(REFERENCE)
    current = load_features(args.batch)

    report = compare_features(reference, current)
    alerts = report["alerts"]
    ref_rate = report["reference_alert_rate"]
    cur_rate = report["current_alert_rate"]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=4))

    print("FLEET MONITORING COMPLETED")
    print("Reference rows:", len(reference))
    print("Current rows:", len(current))
    print("Features monitored:", len(FEATURES))
    print(f"Reference alert rate: {ref_rate:.2%}")
    print(f"Current alert rate: {cur_rate:.2%}")
    print("Monitoring status:", report["status"])
    print("Total alerts:", len(alerts))

    for alert in alerts:
        print("-", alert)

    print("Aggregate monitoring report saved.")


if __name__ == "__main__":
    main()
