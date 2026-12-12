import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import ks_2samp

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


def compare_features(reference, current):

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

    ref_probs = model.predict_proba(reference)[:, 1]
    cur_probs = model.predict_proba(current)[:, 1]

    ref_rate = float(
        (ref_probs >= DECISION_THRESHOLD).mean()
    )
    cur_rate = float(
        (cur_probs >= DECISION_THRESHOLD).mean()
    )

    if abs(cur_rate - ref_rate) >= ALERT_RATE_LIMIT:
        alerts.append("Maintenance alert rate changed")

    report = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "features_monitored": len(FEATURES),
        "decision_threshold": DECISION_THRESHOLD,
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


def monitor_monthly():
    challengers = compare_challengers()

    dataset = pd.read_csv(
        ROOT / "artifacts/processed/features_dataset.csv",
        parse_dates=["date"]
    )

    months = dataset["date"].dt.to_period("M")

    reference = dataset.loc[
        months < pd.Period("2025-07"), FEATURES
    ].apply(pd.to_numeric)

    if reference.empty:
        raise ValueError("Historical reference is empty.")

    reports = {}

    for month in pd.period_range(
        "2025-07", "2025-12", freq="M"
    ):
        current = dataset.loc[
            months == month, FEATURES
        ].apply(pd.to_numeric)

        if current.empty:
            raise ValueError(f"Missing monthly data: {month}")

        report = compare_features(reference, current)

        report["batch"] = str(month)
        report["decision"] = "wait"
        report["decision_reason"] = (
            "Investigate drift and evaluate a challenger before promotion."
            if report["alerts"]
            else "No monitoring thresholds exceeded."
        )

        reports[str(month)] = report

        print(
            f"{month}: {len(current)} rows | "
            f"{len(report['alerts'])} alerts | "
            f"{report['status']}"
        )

        for alert in report["alerts"]:
            print("  -", alert)

    output = OUTPUT.parent / "monthly_monitoring.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(json.dumps({
        "analysis_type": "retrospective_replay",
        "reference_period": "January-June 2025",
        "limitation": (
            "The current champion was trained using some replay months. "
            "Only label-eligible feature records are monitored. "
            "This is not historical live monitoring."
        ),
        "challenger_comparison": challengers,
        "months": reports
    }, indent=4))

    print("MONTHLY MONITORING COMPLETED")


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
