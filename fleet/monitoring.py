import argparse
import hashlib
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

from fleet.features import clean_feature_values
from fleet.promotion import promotion_conditions

# Explicit schema, checked against the saved fitted features and deployed API.
FEATURES = [
    "odometer_km", "km_today", "engine_hours_today", "idle_min",
    "avg_speed_kmh", "harsh_brake_count", "harsh_accel_count",
    "max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v",
    "min_tire_pressure_kpa", "fuel_l_per_100km", "active_fault_codes",
    "cargo_load_pct", "ambient_temp_c", "service_age_days",
]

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


def reaches_limit(value, limit):
    # Inclusive comparison without losing exact percentage-point boundaries
    # to floating-point subtraction.
    return value >= limit or bool(np.isclose(value, limit, rtol=0, atol=1e-12))


def load_features(path):
    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError("Monitoring dataset is empty.")

    return frame[FEATURES].apply(pd.to_numeric)


def compare_features(reference, current, predictor=None, threshold=None):
    if predictor is None or threshold is None:
        from fleet import api
        if list(api.FEATURES) != FEATURES:
            raise ValueError("Monitoring and deployed feature schemas differ.")
        predictor = api.model if predictor is None else predictor
        threshold = api.DECISION_THRESHOLD if threshold is None else threshold
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid monitoring threshold.")
    for frame in (reference, current):
        if frame.empty:
            raise ValueError("Monitoring dataset is empty.")
        if not set(FEATURES).issubset(frame.columns):
            raise ValueError("Missing monitoring features.")
        if np.isinf(frame[FEATURES].to_numpy(dtype=float)).any():
            raise ValueError("Non-finite monitoring features.")
    reference = reference[FEATURES]
    current = current[FEATURES]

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

            if reaches_limit(drift, DRIFT_LIMIT):
                alerts.append(f"Feature drift: {feature}")

        if reaches_limit(cur_missing - ref_missing, MISSING_LIMIT):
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

    if reaches_limit(abs(cur_rate - ref_rate), ALERT_RATE_LIMIT):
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

        conditions = promotion_conditions(
            recall, difference, lower, upper, RULES["promotion"]["minimum_recall"]
        )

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


def monitoring_population(telemetry, labeled):
    """Monitor all cleaned telemetry; never fabricate a target for recent rows."""
    cleaned, _ = clean_feature_values(telemetry)
    population = cleaned[["date", "vehicle_id", *FEATURES]].copy()
    if population.duplicated(["date", "vehicle_id"]).any():
        raise ValueError("Duplicate monitoring vehicle/date keys.")
    if labeled.duplicated(["date", "vehicle_id"]).any():
        raise ValueError("Duplicate labeled vehicle/date keys.")
    # The two routes must generate identical features for every labeled row.
    keys = ["date", "vehicle_id"]
    left = labeled.set_index(keys)[FEATURES].sort_index()
    right = population.set_index(keys)[FEATURES].reindex(left.index)
    if not left.index.isin(population.set_index(keys).index).all():
        raise ValueError("Labeled rows absent from monitoring telemetry.")
    pd.testing.assert_frame_equal(left, right, check_dtype=False,
                                  check_exact=False, rtol=1e-9, atol=1e-9)
    return population


def log_monthly_evidence(report):
    """Record monthly decisions as nested MLflow runs, not deployments."""
    import mlflow

    mlflow.set_tracking_uri((ROOT / "mlruns").resolve().as_uri())
    mlflow.set_experiment("fleet-maintenance-final-project")
    with mlflow.start_run(run_name="monthly-monitoring-replay") as parent:
        mlflow.set_tags({"analysis_type": "retrospective_replay",
                         "historical_precommit_verified": "false",
                         "deployment_modified": "false"})
        mlflow.log_param("policy_sha256", report["policy_sha256"])
        mlflow.log_artifact(str(ROOT / "rules.yaml"), artifact_path="policy")
        report["mlflow_run_id"] = parent.info.run_id
        for month, decision in report["months"].items():
            with mlflow.start_run(run_name=f"replay-{month}", nested=True) as run:
                decision["mlflow_run_id"] = run.info.run_id
                mlflow.log_params({"batch": month, "decision": decision["decision"],
                                   "promotion_decision": decision["promotion_decision"],
                                   "policy_sha256": report["policy_sha256"]})
                mlflow.log_metrics({"monitored_rows": decision["current_rows"],
                                    "evaluation_rows": decision["evaluation_rows"],
                                    "alerts": len(decision["alerts"]),
                                    "alert_rate": decision["current_alert_rate"]})
                comparison = decision.get("model_comparison")
                if comparison:
                    mlflow.log_metrics({
                        "champion_f1": comparison["champion_metrics"]["f1"],
                        "challenger_f1": comparison["challenger_metrics"]["f1"],
                        "challenger_recall": comparison["challenger_recall"],
                        "f1_gain": comparison["f1_improvement"],
                        "ci_lower": comparison["confidence_interval_95"][0],
                        "ci_upper": comparison["confidence_interval_95"][1],
                    })
                mlflow.log_dict(decision, "monthly_decision.json")
        mlflow.log_dict(report, "monthly_monitoring.json")


def monitor_monthly():
    validation_challengers = compare_challengers()

    dataset = pd.read_csv(
        ROOT / "artifacts/processed/features_dataset.csv",
        parse_dates=["date"]
    ).sort_values(["date", "vehicle_id"])

    telemetry = pd.read_csv(
        ROOT / "artifacts/processed/telemetry_clean.csv", parse_dates=["date"]
    )
    population = monitoring_population(telemetry, dataset)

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

        current = population.loc[
            (population["date"] >= batch_start)
            & (population["date"] < next_month)
        ].copy()
        labeled_current = dataset.loc[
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
        evaluation = labeled_current.loc[
            labeled_current["date"] + horizon < next_month
        ].copy()
        report["eventually_labeled_rows"] = len(labeled_current)
        report["unlabeled_rows"] = len(current) - len(labeled_current)

        report["batch"] = str(month)
        report["evaluation_rows"] = len(evaluation)
        report["label_cutoff"] = str(
            (next_month - horizon - pd.Timedelta(days=1)).date()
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

            conditions = promotion_conditions(
                candidate_recall, improvement, lower, upper,
                RULES["promotion"]["minimum_recall"]
            )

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

    result = {
        "analysis_type": "chronological_retrospective_replay",
        "policy_sha256": hashlib.sha256((ROOT / "rules.yaml").read_bytes()).hexdigest(),
        "initial_replay_champion": champion_metadata,
        "reference_period": "Initial historical training partition",
        "historical_precommit_verified": False,
        "automatic_promotion": False,
        "deployment_modified": False,
        "limitation": (
            "Retrospective simulation using the fully ingested dataset. "
            "Training and calibration labels respect simulated date cutoffs. "
            "All cleaned telemetry is monitored, including rows without mature labels. "
            "Preprocessing and model choices were developed retrospectively. "
            "No live historical deployment or independent prospective "
            "validation is claimed."
        ),
        "original_validation_challenger_comparison": validation_challengers,
        "months": reports
    }
    log_monthly_evidence(result)
    output.write_text(json.dumps(result, indent=4, allow_nan=False) + "\n")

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
