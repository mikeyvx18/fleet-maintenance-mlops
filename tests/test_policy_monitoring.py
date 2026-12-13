"""Policy and monitoring regressions; synthetic inputs and temporary outputs."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fleet import monitoring, select_model
from fleet.features import clean_feature_values
from fleet.promotion import promotion_conditions


@pytest.mark.parametrize('recall,gain,lower,expected', [
    (.70, .05, .01, True), (.69, .05, .01, False),
    (.80, .05, 0, False), (.80, .05, -.01, False),
    (.80, 0, -.05, False), (.80, -.03, -.05, False),
])
def test_promotion_gate(recall, gain, lower, expected):
    conditions = promotion_conditions(recall, gain, np.float64(lower), np.float64(.10), .70)
    assert all(conditions.values()) is expected
    json.dumps(conditions)


@pytest.mark.parametrize('lower,upper', [(float('nan'), .1), (.1, .01)])
def test_invalid_promotion_evidence(lower, upper):
    with pytest.raises(ValueError):
        promotion_conditions(.8, .05, lower, upper, .7)


def selection_fixture(monkeypatch, tmp_path, approve, reject=False):
    evidence = Path(select_model.__file__).resolve().parents[1] / 'reports/validation'
    for name in ('recall_constrained_comparison.csv', 'paired_bootstrap_comparison.csv'):
        shutil.copyfile(evidence / name, tmp_path / name)
    if reject:
        path = tmp_path / 'paired_bootstrap_comparison.csv'
        paired = pd.read_csv(path)
        mask = ((paired.model_a == 'dummy_baseline') &
                (paired.model_b == 'logistic_regression') & (paired.metric == 'f1'))
        paired.loc[mask, 'ci_95_upper'] = .01
        paired.to_csv(path, index=False)
    monkeypatch.setattr(select_model, 'REPORT_DIR', tmp_path)
    monkeypatch.setattr(select_model, 'INPUT_FILE', tmp_path / 'recall_constrained_comparison.csv')
    output = tmp_path / 'model_selection.json'
    monkeypatch.setattr(select_model, 'OUTPUT_FILE', output)
    monkeypatch.setattr(sys, 'argv', ['select_model'] + (['--approve-initial'] if approve else []))
    return output


@pytest.mark.parametrize('approve', [False, True])
def test_initial_approval(monkeypatch, tmp_path, approve):
    output = selection_fixture(monkeypatch, tmp_path, approve)
    select_model.main()
    result = json.loads(output.read_text())
    assert result['promotion_evidence']['promotion_eligible'] is True
    assert result['final_champion_confirmed'] is approve
    assert result['test_data_used'] is False


def test_initial_approval_cannot_bypass_gate(monkeypatch, tmp_path):
    output = selection_fixture(monkeypatch, tmp_path, True, reject=True)
    with pytest.raises(RuntimeError, match='Promotion denied'):
        select_model.main()
    assert not output.exists()


class Predictor:
    def predict_proba(self, frame):
        p = np.where(frame['active_fault_codes'].fillna(0).to_numpy() > 0, .8, .2)
        return np.column_stack([1 - p, p])


def frame(n=20):
    data = pd.DataFrame({column: np.ones(n) for column in monitoring.FEATURES})
    data['active_fault_codes'] = 0
    return data


def test_no_drift_wait():
    baseline = frame()
    result = monitoring.compare_features(baseline, baseline.copy(), Predictor(), .5)
    assert result['alerts'] == []
    assert result['recommended_decision'] == 'wait'


def test_ks_at_threshold():
    baseline = frame()
    current = baseline.copy()
    current.loc[:3, 'km_today'] = 2
    result = monitoring.compare_features(baseline, current, Predictor(), .5)
    assert result['feature_monitoring']['km_today']['ks_statistic'] == pytest.approx(.20)
    assert 'Feature drift: km_today' in result['alerts']


def test_missing_at_threshold():
    baseline = frame()
    baseline.loc[:1, 'min_battery_v'] = np.nan
    current = baseline.copy()
    current.loc[2, 'min_battery_v'] = np.nan
    result = monitoring.compare_features(baseline, current, Predictor(), .5)
    assert 'Missing-value increase: min_battery_v' in result['alerts']


def test_alert_rate_at_threshold():
    baseline = frame()
    baseline.loc[:3, 'active_fault_codes'] = 1
    current = baseline.copy()
    current.loc[4:5, 'active_fault_codes'] = 1
    result = monitoring.compare_features(baseline, current, Predictor(), .5)
    assert 'Maintenance alert rate changed' in result['alerts']


def test_all_missing_feature_alert():
    baseline = frame()
    current = baseline.copy()
    current['min_battery_v'] = np.nan
    result = monitoring.compare_features(baseline, current, Predictor(), .5)
    assert 'Insufficient data: min_battery_v' in result['alerts']


@pytest.mark.parametrize('kind', ['empty', 'missing', 'infinite'])
def test_invalid_monitoring_input(kind):
    baseline = frame()
    current = baseline.copy()
    if kind == 'empty':
        current = current.iloc[:0]
    elif kind == 'missing':
        current = current.drop(columns='km_today')
    else:
        current.loc[0, 'km_today'] = np.inf
    with pytest.raises(ValueError):
        monitoring.compare_features(baseline, current, Predictor(), .5)


def telemetry_fixture():
    telemetry = frame(3).drop(columns='service_age_days')
    telemetry['date'] = pd.to_datetime(['2025-12-16', '2025-12-17', '2025-12-31'])
    telemetry['vehicle_id'] = 'V001'
    telemetry['odometer_km'] = [10000., 10100., 100.]
    telemetry['last_service_date'] = '2025-12-01'
    return telemetry


def test_unlabeled_rows_are_monitored_not_labeled():
    telemetry = telemetry_fixture()
    labeled, _ = clean_feature_values(telemetry.iloc[:2])
    labeled[monitoring.TARGET] = [0, 1]
    result = monitoring.monitoring_population(telemetry, labeled)
    assert len(result) == 3
    assert monitoring.TARGET not in result.columns
    assert pd.isna(result.iloc[-1]['odometer_km'])
    assert result.iloc[1]['odometer_km'] == 10100


def test_monitoring_detects_inconsistent_feature_routes():
    telemetry = telemetry_fixture()
    labeled, _ = clean_feature_values(telemetry.iloc[:2])
    labeled.loc[0, 'km_today'] = 123
    with pytest.raises(AssertionError):
        monitoring.monitoring_population(telemetry, labeled)


def test_monthly_tracking_records_runs_without_registry_changes(monkeypatch, tmp_path):
    pytest.importorskip('mlflow')
    (tmp_path / 'rules.yaml').write_text('test: true\n')
    code = """
import sys
from pathlib import Path
import mlflow
from fleet import monitoring
monitoring.ROOT = Path(sys.argv[1])
report = {'policy_sha256': 'test-hash', 'months': {'2025-12': {
    'decision': 'wait', 'promotion_decision': 'retain_champion',
    'current_rows': 20, 'evaluation_rows': 10, 'alerts': [],
    'current_alert_rate': .2,
}}}
monitoring.log_monthly_evidence(report)
client = mlflow.tracking.MlflowClient()
parent = client.get_run(report['mlflow_run_id'])
child = client.get_run(report['months']['2025-12']['mlflow_run_id'])
assert child.data.tags['mlflow.parentRunId'] == parent.info.run_id
assert child.data.metrics['monitored_rows'] == 20
assert child.data.params['promotion_decision'] == 'retain_champion'
"""
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], check=True)


def test_monthly_replay_separates_monitoring_and_mature_evaluation(monkeypatch, tmp_path):
    dates = pd.date_range('2025-01-01', '2025-12-31')
    telemetry = frame(2 * len(dates)).drop(columns='service_age_days')
    telemetry['date'] = dates.repeat(2)
    telemetry['vehicle_id'] = ['V001', 'V002'] * len(dates)
    telemetry['active_fault_codes'] = [0, 1] * len(dates)
    telemetry['last_service_date'] = '2025-01-01'
    # Constant service age keeps unrelated drift out of this synthetic example.
    telemetry['last_service_date'] = telemetry['date']
    telemetry.loc[telemetry['date'].dt.month == 8, 'km_today'] = 2
    eligible = telemetry[telemetry['date'] <= pd.Timestamp('2025-12-17')]
    labeled, _ = clean_feature_values(eligible)
    labeled[monitoring.TARGET] = labeled['active_fault_codes']
    processed = tmp_path / 'artifacts/processed'
    processed.mkdir(parents=True)
    telemetry.to_csv(processed / 'telemetry_clean.csv', index=False)
    labeled.to_csv(processed / 'features_dataset.csv', index=False)
    (tmp_path / 'rules.yaml').write_text('synthetic fixture, no historical claim')
    monkeypatch.setattr(monitoring, 'ROOT', tmp_path)
    monkeypatch.setattr(monitoring, 'OUTPUT', tmp_path / 'artifacts/reports/monitoring_summary.json')
    monkeypatch.setattr(monitoring, 'compare_challengers', lambda: [])
    def fit_stub(dataset, as_of, name):
        monitoring.historical_partitions(dataset, as_of)
        return Predictor(), .5, {'model': name}
    monkeypatch.setattr(monitoring, 'fit_replay_model', fit_stub)
    monkeypatch.setattr(monitoring, 'paired_bootstrap_metrics',
                        lambda *a, **kw: ({'champion': {'f1': [1., 1.]},
                                           'challenger': {'f1': [1., 1.]}}, 2, 0))
    monkeypatch.setattr(monitoring, 'log_monthly_evidence', lambda report: None)
    monitoring.monitor_monthly()
    result = json.loads((monitoring.OUTPUT.parent / 'monthly_monitoring.json').read_text())
    assert len(result['months']) == 6
    assert result['months']['2025-07']['decision'] == 'wait'
    assert result['months']['2025-08']['decision'] == 'retrain'
    assert result['months']['2025-08']['promotion_decision'] == 'retain_champion'
    december = result['months']['2025-12']
    assert december['current_rows'] == 62
    assert december['evaluation_rows'] == 34
    assert december['unlabeled_rows'] == 28
    assert december['label_cutoff'] == '2025-12-17'
    assert result['deployment_modified'] is False
