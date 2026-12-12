# Fleet Maintenance Prediction — MLOps Final Project

A local MLOps system that identifies vehicle-days with elevated risk of an unplanned repair in the next **14 days**. It turns monthly fleet records into validated data, trains and compares classifiers, registers the approved model, serves predictions through an authenticated API, and evaluates drift.

The data is synthetic fleet data supplied by the course. Results are not evidence of performance on real vehicles.

**Champion:** Logistic Regression · **Test recall:** 83.24% · **Test F1:** 0.4919 · **Pipeline:** 14 stages · **Tests:** 24 passed

[Model card](docs/MODEL_CARD.md) | [Threat model](docs/threat_model.md) | [Decision rules](rules.yaml) | [Published evidence](reports/) | [GitHub Actions](https://github.com/mikeyvx18/fleet-maintenance-mlops/actions)

## 1. Run from a fresh clone

Use Python 3.11, Git and a Bash-compatible terminal (Linux or WSL). All training and serving run locally. Internet access and access to the instructor's course repository are needed to install dependencies and obtain data.

### 1.1 Install

```bash
git clone --branch final https://github.com/mikeyvx18/fleet-maintenance-mlops.git
cd fleet-maintenance-mlops
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

The `final` tag identifies the version intended for grading. Dependencies are pinned in [requirements.txt](requirements.txt).

### 1.2 Obtain the course data

```bash
git clone https://github.com/MLOps-class/mlops-course-material.git ../mlops-course-material
mkdir -p project/data
cp -a ../mlops-course-material/project/data/history project/data/
cp -a ../mlops-course-material/project/data/batches project/data/
```

If the course repository is already cloned, use its existing location in the two copy commands instead. The data must include January–June history and July–December batches, with their original filenames. Raw files are excluded from this public repository and must not be edited.

### 1.3 Run the complete pipeline

```bash
python scripts/run_pipeline.py --approve-initial
```

The flag explicitly authorizes the initial champion if it meets the promotion conditions. The pipeline verifies DVC data, cleans records, constructs labels and features, trains models, evaluates and registers the champion, and generates monitoring reports. It stops on any failed stage.

Expected: `END-TO-END PIPELINE COMPLETED`. The final implementation passed all 14 stages in 182.13 seconds during the isolated local verification on December 12, 2026. Timing varies by machine. This check reused a previously validated Python environment and local copies of the course data. A separate earlier dedicated-repository clone completed in 87.98 seconds before the expanded monthly replay.

**Repeat runs:** the initial-training script refuses to overwrite an existing deployment configuration. Use a new clone for a full repeat demonstration; do not delete an existing registry or deployment.

### 1.4 Run the tests

After pipeline registration:

```bash
python -m pytest tests/ -q
```

Expected: `24 passed`. The final local run completed in 3.50 seconds, with three nonfatal dependency warnings.

### 1.5 Serve the model

In terminal 1 (repository root, activated environment):

```bash
read -rsp 'Enter local API key: ' FLEET_API_KEY
export FLEET_API_KEY
echo
python -m uvicorn fleet.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000/docs> for interactive API requests. Use `X-API-Key` with the local key for prediction endpoints.

In terminal 2 (same repository root and environment), check the registered model:

```bash
curl -s http://127.0.0.1:8000/health
```

For a sample prediction, enter the same key in terminal 2 and submit one example vehicle-day:

```bash
source .venv/bin/activate
read -rsp 'Enter the same API key: ' FLEET_API_KEY
export FLEET_API_KEY
echo
curl -s http://127.0.0.1:8000/predict \
  -H "X-API-Key: $FLEET_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"odometer_km":176000,"km_today":95,"engine_hours_today":8.5,"idle_min":45,"avg_speed_kmh":42,"harsh_brake_count":2,"harsh_accel_count":1,"max_engine_temp_c":98,"min_oil_pressure_kpa":210,"min_battery_v":12.2,"min_tire_pressure_kpa":230,"fuel_l_per_100km":18.5,"active_fault_codes":1,"cargo_load_pct":65,"ambient_temp_c":22,"service_age_days":75}'
```

The response includes the risk score, binary prediction, threshold, horizon and interpretation. This example contains no driver information.

### 1.6 Timing, monitoring and experiment tracking

| To reproduce | Command | Prerequisite / output |
|---|---|---|
| Sequential versus batch HTTP | `python -m fleet.benchmark_serving` | Running API, matching key; `artifacts/reports/serving_latency_comparison.json` |
| Load test (extra) | `python -m fleet.benchmark_serving --load-test` | One running API worker, matching key; `artifacts/reports/load_test_results.json` |
| Aggregate drift | `python -m fleet.monitoring` | Completed pipeline; `artifacts/reports/monitoring_summary.json` |
| Monthly replay | `python -m fleet.monitoring --monthly` | Completed pipeline; `artifacts/reports/monthly_monitoring.json` |
| MLflow UI | `mlflow ui --backend-store-uri ./mlruns` | Completed registration; open <http://localhost:5000> |

Generated files are under `artifacts/`; the checked-in evidence under `reports/` records completed runs. Regenerated timings and local registry run IDs may differ.

## 2. What is where

| Requirement | Source and evidence |
|---|---|
| 1. Reproducibility | [requirements.txt](requirements.txt), Section 1 |
| 2. Ingestion | [scripts/run_ingestion.py](scripts/run_ingestion.py), [fleet/ingest.py](fleet/ingest.py) |
| 3. Shared preprocessing | [fleet/train_models.py](fleet/train_models.py), [fleet/api.py](fleet/api.py) |
| 4. Validation and rollback | [fleet/ingest.py](fleet/ingest.py), [DVC metadata](dataset_versions/), [rollback report](reports/validation/dataset_rollback.json) |
| 5. Evaluation and promotion | [threshold tuning](fleet/tune_thresholds.py), [paired comparison](fleet/paired_model_comparison.py), [selection](fleet/select_model.py), [rules](rules.yaml), [MLflow registration](fleet/track_experiment.py). Historical precommit timing unverified. |
| 6. Serving | [fleet/api.py](fleet/api.py), [benchmark code](fleet/benchmark_serving.py), [timing evidence](reports/serving_latency_comparison.json) |
| 7. Tests and CI | [tests](tests/), [workflow](.github/workflows/fleet-project-ci.yml), Section 7 |
| 8. Orchestration | [scripts/run_pipeline.py](scripts/run_pipeline.py) |
| 9. Drift and decisions | [fleet/monitoring.py](fleet/monitoring.py), [monthly report](reports/monthly_monitoring.json); retrospective replay |
| 10. Model card and threat model | [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/threat_model.md](docs/threat_model.md) |
| Extra: load testing | [fleet/benchmark_serving.py](fleet/benchmark_serving.py), [load-test evidence](reports/load_test_results.json) |

### Repository map

```text
fleet/                  Model, data processing, evaluation and API modules
scripts/                Pipeline entry point, ingestion and DVC reconstruction
tests/                  Data, model and API tests
dataset_versions/       DVC snapshot metadata
docs/                   Model card and threat model
reports/                Published evaluation, monitoring and serving evidence
  validation/           Selection, statistics, registration and rollback reports
examples/               Example API requests
project/                Local configuration example and course dataset location
.github/workflows/      GitHub Actions workflow
requirements.txt        Pinned Python dependencies
rules.yaml              Model selection, promotion and drift policy
```

### Individual pipeline stages

Run these in order from a fresh setup, or use the single orchestration command in Section 1.3. Each stage depends on earlier outputs. The initial approval command must be used only for an eligible initial champion.

| Stage | Command | Result |
|---:|---|---|
| 1 | `python scripts/rebuild_dataset_versions.py` | Reconstruct and verify DVC snapshots |
| 2 | `python scripts/run_ingestion.py` | Cleaned records and ingestion audit |
| 3 | `python -m fleet.labels` | Labeled vehicle-days and label audit |
| 4 | `python -m fleet.features` | `features_dataset.csv`, feature audit |
| 5 | `python -m fleet.split_data` | Training, validation and test CSVs |
| 6 | `python -m fleet.train_models` | Fitted models, validation predictions and metrics |
| 7 | `python -m fleet.tune_thresholds` | Recall-constrained threshold comparison |
| 8 | `python -m fleet.paired_model_comparison` | Paired bootstrap comparison CSV |
| 9 | `python -m fleet.select_model --approve-initial` | Champion selection report |
| 10 | `python -m fleet.evaluate_test` | Final test metrics |
| 11 | `python -m fleet.plot_evaluation` | Five evaluation figures |
| 12 | `python -m fleet.track_experiment` | MLflow model and deployment configuration |
| 13 | `python -m fleet.monitoring` | Aggregate drift summary |
| 14 | `python -m fleet.monitoring --monthly` | Six monthly decisions |

## 3. Data, cleaning and versioning

The course supplied vehicle master data, daily telemetry and planned/unplanned repair logs. There are 200 vehicles, 51,310 cleaned telemetry records and 1,157 cleaned repair records. After excluding observations without a complete outcome window, 49,386 vehicle-days remain (6,415 positive; 12.99%). The model uses 16 numeric features.

### Cleaning and validation

| Problem | Action |
|---|---|
| Inconsistent vehicle IDs | Normalize and match against vehicle master |
| Invalid dates, October day-first format | Reject invalid dates; explicitly parse October dates |
| October Fahrenheit readings | Convert to Celsius; values outside 150–300°F become missing |
| Celsius sentinel values | Treat -999 and 255 as missing engine temperature |
| September repeats August 27–31 | Remove repeated records |
| Exact and firmware-only duplicates | Drop firmware metadata and deduplicate |
| Conflicting telemetry keys | Reject conflicting vehicle/date records |
| Invalid repair status or duplicate repair IDs | Require Y/N and unique repair IDs |
| Daily distance below 0 or above 1,000 km | Set missing (106 and 42 corrections in feature audit) |
| Odometer decrease over 1,000 km | Set missing using previous observation (47) |
| Sensor -999 values | Set missing in oil pressure (111), battery voltage (105), fuel use (121) |
| Service age | Derive days since last service; negative values become missing (0 corrections) |
| Driver names and IDs | Remove from model inputs and avoid in logs/examples |

The feature stage preserved all 49,386 labeled rows. Counts above are measurement corrections, not counts of distinct vehicle-days. They can be reproduced in `artifacts/processed/feature_cleaning_audit.json`; ingestion and label audits are generated in the same directory. See [ingestion](fleet/ingest.py) and [features](fleet/features.py). The numeric cleaning limits are project rules, not certified physical safety limits.

Missing files are retried up to three attempts; unrecoverable reads, missing required columns, invalid keys or conflicting records stop processing. Cleaned files are written separately from the raw source. Missing numeric readings are imputed in the fitted model pipeline.

### Target and temporal leakage prevention

A positive label means an unplanned repair (`planned=N`) for the same vehicle strictly after the observation date, within 14 days. Same-day repairs do not count. The final eligible observation date is December 17, 2025; the newest 1,924 vehicle-days lack a complete label window and are excluded from labeled data. [Label implementation](fleet/labels.py).

| Split | Period (2025) | Rows |
|---|---|---:|
| Training | Jan 1 – Aug 31 | 34,221 |
| Validation | Sep 15 – Oct 31 | 6,709 |
| Test | Nov 15 – Dec 17 | 4,474 |
| Embargo | Sep 1–14 and Nov 1–14 | 3,982 |

Chronological order and 14-day gaps prevent overlapping outcome windows between partitions. The pipeline fits preprocessing on training rows only. Dates, vehicle IDs and future repairs are not inputs. The final test is excluded from initial model/threshold selection. Reproduce the split with [split_data.py](fleet/split_data.py) and inspect `artifacts/splits/split_audit.json`.

### DVC snapshots and rollback

| Version | Contents |
|---|---|
| `history_v1` | January–June history |
| `full_v2` | History plus July–December batches |

```bash
python scripts/rebuild_dataset_versions.py
dvc checkout dataset_versions/history_v1.dvc
```

The reconstruction script uses the original course files to populate the local cache and verify the committed metadata. The historical rollback check matched SHA-256 hashes for all 14 historical files. See [rollback evidence](reports/validation/dataset_rollback.json). No public DVC remote is required or provided.

## 4. Models, preprocessing and promotion

Four models were compared: a class-prior DummyClassifier, Logistic Regression, Random Forest and HistGradientBoosting. The fitted Logistic Regression pipeline contains median imputation with missingness indicators, feature standardization and a class-weighted classifier. MLflow stores that fitted pipeline; the API does not refit it.

The [decision policy](rules.yaml) selects the highest validation F1 subject to recall ≥ 70%. Promotion requires improved F1, a positive lower bound of the paired 95% F1-gain interval, and human approval. The comparison resamples whole vehicles 2,000 times because observations from the same vehicle are correlated. Automatic promotion is disabled.

**Historical limitation:** these rules were documented retrospectively; the required commitment before examining October and November is not verified. Neither the replay nor this documentation changes that fact.

## 5. Results and decisions

### 5.1 Baseline versus champion (same validation data)

| Model | F1 | Average precision |
|---|---:|---:|
| Dummy baseline | 0.0000 | 0.1394 |
| **Logistic Regression** | **0.3781** | 0.3302 |
| Random Forest | 0.3724 | 0.3171 |
| HistGradientBoosting | 0.3767 | 0.3359 |

Logistic Regression reached 70.91% recall at threshold 0.5010293. Its F1 gain over the dummy baseline was 0.3781 (95% paired CI [0.3309, 0.4220]). The baseline predicts no positive cases at its default 0.5 threshold. Neither alternative passed the promotion gate against Logistic Regression; the comparison does not establish statistically significant superiority over both alternatives.

Evidence: [selection](reports/validation/model_selection.json), [paired bootstrap](reports/validation/paired_bootstrap_comparison.csv), [bootstrap metadata](reports/validation/paired_bootstrap_metadata.json), [validation challenger decisions](reports/challenger_comparison.json).

### 5.2 Final chronological test

| Metric | Value | Metric | Value |
|---|---:|---|---:|
| Accuracy | 65.82% | Balanced accuracy | 72.37% |
| Recall | 83.24% | Precision | 34.91% |
| F1 | 0.4919 | ROC-AUC | 0.8057 |
| Average precision | 0.5245 | Specificity | 61.51% |
| Brier score | 0.2154 | Test rows | 4,474 |

Confusion matrix: 740 true positives, 2,205 true negatives, 1,380 false positives and 149 false negatives. Recall is prioritized for maintenance screening, but false alarms and missed cases remain significant. [Test evidence](reports/validation/final_test_metrics.json).

### 5.3 Drift and monthly decisions

The aggregate check compares the registered model's training and test features. Its alert rate rose from 34.37% to 47.38% (+13.01 percentage points); daily distance, cargo load and ambient temperature also triggered alerts. Reproduce via `python -m fleet.monitoring`.

Monthly replay uses a separate historical Logistic Regression champion trained Jan 1–May 3, calibrated May 18–Jun 16, and fixed at threshold 0.4924461. On a drift alert it evaluates a fresh HistGradientBoosting challenger trained/calibrated with data available before the corresponding month; both score the same mature-label monthly subset. This does not change the deployed champion.

Alerts: KS statistic ≥ 0.20, missing-value rate increase ≥ 5 percentage points, or absolute prediction alert-rate change ≥ 10 percentage points. Entirely missing feature distributions also trigger review.

| Month | Monitored rows | Drift alerts | Champion F1 | Candidate F1 | 95% CI of F1 gain | Decision |
|---|---:|---|---:|---:|---|---|
| Jul | 4,453 | Engine & ambient temperature | 0.4278 | 0.3533 | [-0.1177, -0.0330] | Retrain; retain |
| Aug | 4,211 | Engine & ambient temperature | 0.3986 | 0.3091 | [-0.1249, -0.0532] | Retrain; retain |
| Sep | 4,320 | Engine & ambient temperature | 0.3410 | 0.3299 | [-0.0395, 0.0177] | Retrain; retain |
| Oct | 4,370 | Engine & ambient temperature | 0.4191 | 0.4087 | [-0.0360, 0.0144] | Retrain; retain |
| Nov | 4,028 | Distance, engine hours, cargo, alert rate | 0.4453 | 0.4526 | [-0.0154, 0.0294] | Retrain; retain |
| Dec | 2,447 | Distance, cargo, alert rate | 0.4896 | 0.5109 | [-0.0047, 0.0477] | Retrain; retain |

November and December candidates improved observed F1 but their confidence intervals crossed zero. All six candidates were rejected by the promotion gate. The July–October temperature alerts may reflect seasonal effects rather than model degradation. December monitoring covers only available label-eligible features, not every raw December observation.

[Monthly report with feature KS values, mature evaluation row counts, training/calibration dates and promotion conditions](reports/monthly_monitoring.json). This is a retrospective simulation over fully ingested data, not a record of live historical deployment or independent prospective validation. Replay results are not used to replace the final registered model.

## 6. MLflow, serving and performance

Experiment: `fleet-maintenance-final-project`. Registered model: `FleetMaintenanceModel`. The original local registry produced version 2; the final isolated verification created version 1 in a separate registry (run `04d9c53afe6d4a1c951d12b553b156ae`). The actual served version and threshold come from the local `artifacts/reports/deployment_config.json`. [Original registration evidence](reports/validation/registration_summary.json).

| Endpoint | Function |
|---|---|
| `GET /health` | Model and service status, no key required |
| `POST /predict` | One vehicle-day |
| `POST /predict/batch` | 1–500 vehicle-days, body `{"records": [...]}` |

Prediction endpoints require `X-API-Key` (401 for incorrect/missing key; 503 if authentication is not configured). The schema rejects unknown fields, nonfinite readings and negative event counts; selected measurement fields accept null. The caller must supply already-normalized engineered features. See [API code](fleet/api.py).

### HTTP timing

100 observations, five repetitions, median total elapsed time:

| Individual requests | One batch request | Observed speedup |
|---:|---:|---:|
| 1.061660 s | 0.016379 s | 64.82× |

[Timing report](reports/serving_latency_comparison.json). This compares two HTTP request modes, not in-process inference with HTTP.

### Extra — load test and latency budget

One local API worker, 160 measured requests per concurrency level, 800 successful requests total. Budget: P95 ≤ 100 ms and zero failed requests.

| Clients | Median (ms) | P95 (ms) | Requests/sec | Budget |
|---:|---:|---:|---:|---|
| 1 | 9.81 | 15.97 | 94.98 | Pass |
| 2 | 21.59 | 33.19 | 87.08 | Pass |
| 4 | 35.16 | 47.76 | 113.39 | Pass |
| 8 | 62.68 | 87.99 | 123.45 | Pass |
| 16 | 118.38 | 159.91 | 129.72 | Fail |

Eight concurrent clients provided the highest observed throughput within budget (123.45 requests/sec). These short local measurements are not sustained production capacity guarantees. [Load-test report](reports/load_test_results.json); reproduce using Section 1.6.

## 7. Tests and CI

| Test group | File | Coverage |
|---|---|---|
| Data (8) | [test_ingestion.py](tests/test_ingestion.py) | Schema, duplicate and format handling, temperature conversion |
| Model (8) | [test_model.py](tests/test_model.py) | Fitted model and preprocessing behavior |
| API (8) | [test_api.py](tests/test_api.py) | Authentication, inputs, missing values, single and batch predictions |

CI installs dependencies, registers a synthetic fixture model and runs the tests. It does not download the raw course data or verify the complete actual-data training pipeline. The isolated local actual-data run provides separate end-to-end evidence. [Workflow](.github/workflows/fleet-project-ci.yml).

- [Green — dedicated repository](https://github.com/mikeyvx18/fleet-maintenance-mlops/actions/runs/49025872390): successful 24-test run on initial migration commit `e239db7`.
- [Green — original development repository](https://github.com/mikeyvx18/mikeyvx18-mlops-course/actions/runs/49019424032): 24 tests passed.
- [Red — original development repository](https://github.com/mikeyvx18/mikeyvx18-mlops-course/actions/runs/49020999486/job/150782352192): controlled failure in an isolated branch, with a synthetic batch missing `km_today`. Validation raised `DataValidationError`; 1 failed, 24 passed. The deliberately failing demonstration is not included in the working submission.

## 8. Limitations, privacy and responsible use

See the [model card](docs/MODEL_CARD.md) and [threat model](docs/threat_model.md). This is an educational prototype: synthetic data, class imbalance, incomplete recent labels, false alarms, missed repair cases, seasonal shifts and retrospective evaluation limit its applicability. The current scores are not guaranteed calibrated real-world probabilities. Drivers must never be evaluated or penalized using this model. Personal identifiers are excluded; subgroup fairness has not been established quantitatively. API access uses a local shared key, not production TLS or comprehensive access controls. Human review is required for maintenance and model promotion decisions. A dedicated future-data mutation/label-boundary automated test is not part of the current 24-test suite.

## 9. AI assistance and development history

ChatGPT assisted with implementation, debugging, repository organization, testing and documentation. The project owner is responsible for reviewing the work, executing the verification runs and explaining the submitted system.

The project was originally developed in [mikeyvx18/mlops-course](https://github.com/mikeyvx18/mikeyvx18-mlops-course), then migrated from commit `a0aa44d` into this focused repository. Historical development and CI evidence remain available there. The implementation was verified at commit `bb666d9`. Subsequent changes improve documentation only.
