import json
import sys

import pandas as pd
import pytest

from fleet import select_model, monitoring


def prepare_selection(monkeypatch, tmp_path, recall=0.80,
                      lower=0.10, upper=0.30,
                      baseline_f1=0.0, approve=False):

    metrics = pd.DataFrame([
        {
            "model": "dummy_baseline",
            "threshold": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0, "fp": 0, "tn": 10, "fn": 10,
        },
        {
            "model": "logistic_regression",
            "threshold": 0.5,
            "precision": 0.8,
            "recall": recall,
            "f1": 0.8,
            "tp": 8, "fp": 2, "tn": 8, "fn": 2,
        },
    ])

    paired = pd.DataFrame([{
        "model_a": "dummy_baseline",
        "model_b": "logistic_regression",
        "metric": "f1",
        "observed_model_a": baseline_f1,
        "observed_model_b": 0.8,
        "ci_95_lower": -upper,
        "ci_95_upper": -lower,
    }])

    input_file = tmp_path / "recall_constrained_comparison.csv"
    output_file = tmp_path / "model_selection.json"

    metrics.to_csv(input_file, index=False)
    paired.to_csv(
        tmp_path / "paired_bootstrap_comparison.csv",
        index=False
    )

    monkeypatch.setattr(select_model, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(select_model, "INPUT_FILE", input_file)
    monkeypatch.setattr(select_model, "OUTPUT_FILE", output_file)

    args = ["select_model"]

    if approve:
        args.append("--approve-initial")

    monkeypatch.setattr(sys, "argv", args)

    return output_file


def test_human_approval_required(monkeypatch, tmp_path):
    output = prepare_selection(monkeypatch, tmp_path)
    select_model.main()

    report = json.loads(output.read_text())

    assert report["promotion_evidence"]["promotion_eligible"]
    assert report["final_champion_confirmed"] is False
    assert report["status"] == "promotion_eligible_pending_approval"


def test_explicit_approval_promotes(monkeypatch, tmp_path):
    output = prepare_selection(
        monkeypatch, tmp_path, approve=True
    )
    select_model.main()

    report = json.loads(output.read_text())

    assert report["final_champion_confirmed"] is True
    assert report["champion_model"] == "logistic_regression"
    assert report["approval"]["approved"] is True


@pytest.mark.parametrize("lower", [-0.01, 0.0])
def test_nonpositive_confidence_bound_rejected(
    monkeypatch, tmp_path, lower
):
    output = prepare_selection(
        monkeypatch, tmp_path, lower=lower
    )
    select_model.main()

    report = json.loads(output.read_text())

    assert not report["promotion_evidence"]["promotion_eligible"]
    assert not report["final_champion_confirmed"]
    assert report["status"] == "promotion_rejected"


def test_approval_cannot_override_failed_gate(
    monkeypatch, tmp_path
):
    output = prepare_selection(
        monkeypatch, tmp_path,
        lower=-0.01, approve=True
    )

    with pytest.raises(RuntimeError, match="Promotion denied"):
        select_model.main()

    assert not output.exists()


def test_minimum_recall_enforced(monkeypatch, tmp_path):
    prepare_selection(
        monkeypatch, tmp_path, recall=0.69
    )

    with pytest.raises(RuntimeError, match="minimum recall"):
        select_model.main()


def test_no_f1_improvement_rejected(monkeypatch, tmp_path):
    output = prepare_selection(
        monkeypatch, tmp_path,
        baseline_f1=0.8,
        lower=-0.05, upper=0.05
    )
    select_model.main()

    report = json.loads(output.read_text())

    assert not report["promotion_evidence"]["conditions"][
        "baseline_f1_improved"
    ]
    assert report["status"] == "promotion_rejected"


def historical_data():
    dates = pd.date_range("2025-01-01", "2025-07-31")

    return pd.DataFrame({
        "date": dates,
        monitoring.TARGET: [i % 2 for i in range(len(dates))]
    })


def test_historical_partition_boundaries():
    as_of = pd.Timestamp("2025-07-01")

    train, calibration = monitoring.historical_partitions(
        historical_data(), as_of
    )

    horizon = pd.Timedelta(days=14)

    assert train["date"].max() == pd.Timestamp("2025-05-03")
    assert calibration["date"].min() == pd.Timestamp("2025-05-18")
    assert calibration["date"].max() == pd.Timestamp("2025-06-16")

    assert train["date"].max() + horizon < calibration["date"].min()
    assert calibration["date"].max() + horizon < as_of


def test_future_labels_cannot_change_historical_partitions():
    data = historical_data()
    as_of = pd.Timestamp("2025-07-01")

    train_before, cal_before = monitoring.historical_partitions(
        data, as_of
    )

    changed = data.copy()
    changed.loc[
        changed["date"] >= as_of, monitoring.TARGET
    ] = 1

    train_after, cal_after = monitoring.historical_partitions(
        changed, as_of
    )

    pd.testing.assert_frame_equal(train_before, train_after)
    pd.testing.assert_frame_equal(cal_before, cal_after)


def test_insufficient_historical_labels_rejected():
    data = historical_data()
    data[monitoring.TARGET] = 0

    with pytest.raises(ValueError, match="Insufficient historical"):
        monitoring.historical_partitions(
            data, pd.Timestamp("2025-07-01")
        )
