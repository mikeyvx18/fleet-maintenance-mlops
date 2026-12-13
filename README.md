# Fleet Maintenance Prediction — MLOps Final Project

**ITS 58100 — MLOps final project**

A local MLOps system that identifies vehicle-days with elevated risk of an unplanned repair in the next **14 days**. It turns monthly fleet records into validated data, trains and compares classifiers, registers the approved model, serves predictions through an authenticated API, and evaluates drift.

The data is synthetic fleet data supplied by the course. Results are not evidence of performance on real vehicles.

**Champion:** Logistic Regression · **Test recall:** 83.24% · **Test F1:** 0.4919 · **Pipeline:** 14 stages · **Tests:** 66 passed

[Model card](docs/MODEL_CARD.md) | [Threat model](docs/threat_model.md) | [Decision rules](rules.yaml) | [Published evidence](reports/) | [GitHub Actions](https://github.com/mikeyvx18/fleet-maintenance-mlops/actions)

### Objective and system design

The goal is maintenance screening: prioritize vehicles for inspection before an unplanned repair, rather than replace a mechanic's judgment. The engineering objectives are reproducible training, strict data checks, repeatable model evaluation, authenticated serving and evidence-based model review.

```mermaid
flowchart TD
    A[Course history and monthly batches] --> B[DVC reconstruction and ingestion]
    B --> C[Labels and feature engineering]
    C --> D[Chronological split with embargo]
    D --> E[Train baseline and three classifiers]
    E --> F[Validation thresholds and paired bootstrap]
    F --> G[Human-approved champion]
    G --> H[Held-out test and evaluation figures]
    H --> I[MLflow registry and fitted pipeline]
    I --> J[Authenticated FastAPI service]
    C --> K[Retrospective monthly drift replay]
    K --> L[Challenger evaluation and promotion recommendation]
    L --> M[Human review; no automatic deployment]
```

The training/registration path and the monthly replay are distinct: the replay uses a separate historical champion and does not overwrite the deployed model. GitHub Actions tests the implementation independently of the raw course files.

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

The `final` tag identifies the version intended for grading. The original implementation was verified at `bb666d9`. The requirements 5 and 9 upgrade was subsequently verified end to end; see [upgrade verification](reports/upgrade_verification.json). Dependencies are pinned in [requirements.txt](requirements.txt).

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

Expected: `END-TO-END PIPELINE COMPLETED`. The upgraded implementation passed all 14 stages in 179.09 seconds during isolated local verification on December 12, 2026 ([verification evidence](reports/upgrade_verification.json)). Timing varies by machine. This check reused a previously validated Python environment and local copies of the course data. A separate earlier dedicated-repository clone completed in 87.98 seconds before the expanded monthly replay.

**Repeat runs:** the initial-training script refuses to overwrite an existing deployment configuration. Use a new clone for a full repeat demonstration; do not delete an existing registry or deployment.

### 1.4 Run the tests

After pipeline registration:

```bash
python -m pytest tests/ -q
```

Expected: `66 passed`. The upgraded local run completed in 6.63 seconds, with three nonfatal dependency warnings. See [verification evidence](reports/upgrade_verification.json).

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

### 1.7 Main generated outputs

| Location | Contents |
|---|---|
| `artifacts/processed/` | Clean telemetry and repairs, ingestion audit, labeled dataset, feature dataset and feature-cleaning audit |
| `artifacts/splits/` | Train, validation and test CSVs; split audit |
| `artifacts/models/` | Fitted model files |
| `artifacts/reports/` | Training metadata, validation predictions, threshold analyses, selection, test metrics, deployment configuration and monitoring reports |
| `mlruns/` | Local MLflow tracking and registry |
| `dataset_versions/` and local DVC cache | Reconstructed dataset snapshots |
| [reports/](reports/) | Published aggregate evidence, not the raw training data |

The generated training and prediction tables stay local; the repository contains summary evidence and figures. The API should be stopped with Ctrl+C after the demonstration.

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

The course supplied a vehicle master, daily telemetry and planned/unplanned repair logs. Each monthly batch has telemetry and repair files. No outside data is used.

| Data stage | Records |
|---|---:|
| Vehicles | 200 |
| January–June raw telemetry | 25,759 |
| July–December raw telemetry | 26,594 |
| Combined raw telemetry | 52,353 |
| Cleaned telemetry | 51,310 |
| Telemetry rows removed | 1,043 |
| January–June repair records | 529 |
| July–December repair records | 628 |
| Cleaned repair records | 1,157 |
| Recent telemetry excluded from training labels, retained for monitoring | 1,924 |
| Labeled vehicle-days | 49,386 |
| Positive labels | 6,415 (12.99%) |
| Negative labels | 42,971 |
| Numeric model features | 16 |

Evidence: actual ingestion, label and feature-stage outputs from the verified local pipeline; reproduce with Sections 1.3 and 2. The 1,043 removed rows are the difference between raw and cleaned telemetry, not a count of distinct vehicles.

### Features and their purpose

All 16 inputs are numeric. The table describes why each is a plausible screening input, not a measured causal or feature-importance result.

| Feature | Meaning and rationale |
|---|---|
| `odometer_km` | Cumulative distance; possible wear indicator |
| `km_today` | Daily distance; workload |
| `engine_hours_today` | Daily engine operating hours; utilization |
| `idle_min` | Idling duration; engine use without movement |
| `avg_speed_kmh` | Average speed; operating pattern |
| `harsh_brake_count` | Braking events; driving stress proxy |
| `harsh_accel_count` | Acceleration events; driving stress proxy |
| `max_engine_temp_c` | Maximum engine temperature; thermal condition |
| `min_oil_pressure_kpa` | Minimum oil pressure; lubrication condition |
| `min_battery_v` | Minimum battery voltage; electrical condition |
| `min_tire_pressure_kpa` | Minimum tire pressure; tire condition |
| `fuel_l_per_100km` | Fuel consumption; operating efficiency |
| `active_fault_codes` | Active diagnostic fault count |
| `cargo_load_pct` | Cargo load; operating demand |
| `ambient_temp_c` | Outside temperature; environmental context |
| `service_age_days` | Days since last recorded service; maintenance recency |

[Feature implementation](fleet/features.py) and [training implementation](fleet/train_models.py). Dates and vehicle IDs are retained for labels, chronological splits and clustered evaluation but are not model inputs. No rolling-window features, make/depot encodings or driver identity are used.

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

### Actual ingestion audit

| Audit measurement | Count |
|---|---:|
| September overlap rows removed | 639 |
| Exact duplicate rows removed | 387 |
| Firmware-only duplicate rows removed | 17 |
| Remaining identical vehicle/date rows removed | 0 |
| Conflicting vehicle/date groups | 0 |
| Planned repair records | 485 |
| Unplanned repair records | 672 |
| Duplicate repair IDs | 0 |

Source: `artifacts/processed/ingestion_audit.json` from the completed pipeline. The audit counts deduplication and overlap removal separately. ID normalization and temperature conversion are implemented, but this audit does not record separate counts for every cell-level correction; such counts are not asserted.

### Fail-loud validation and recovery

The implementation stops rather than silently accepting a bad dataset when CSV reads fail after three attempts, required columns are absent, required dates or IDs are invalid, master IDs are duplicate or ambiguous, telemetry references unknown vehicles, October is missing its expected Fahrenheit column (or another month lacks Celsius), vehicle/date groups conflict, or repair IDs/statuses are invalid. Numeric sensor problems that can be handled are converted to missing and imputed later; raw files are never changed. The pipeline writes cleaned copies separately and logs read failures.

**Observed handling:** July firmware-only duplicates and September overlap are handled by the ingestion rules; October dates and Fahrenheit values are normalized before downstream features. Successful full-data ingestion does not prove that every historical batch had an independently recorded validation run. No independently recorded initial October failure-and-rerun is claimed. The controlled missing-column failure is linked in Section 7. If validation fails, fix the data-handling rule or obtain a correct source file, then rerun from a clean setup; do not approve a model from invalid inputs.

### Target and temporal leakage prevention

A positive label means an unplanned repair (`planned=N`) for the same vehicle strictly after the observation date, within 14 days. Same-day repairs do not count. The label is `target_unplanned_repair_14d`; the implementation searches future unplanned repair dates for each vehicle. The final eligible observation date is December 17, 2025; the newest 1,924 vehicle-days lack a complete label window and are excluded from labeled data. [Label implementation](fleet/labels.py).

| Split | Period (2025) | Rows | Positive | Negative | Positive rate |
|---|---|---:|---:|---:|---:|
| Training | Jan 1 – Aug 31 | 34,221 | 4,011 | 30,210 | 11.72% |
| Validation | Sep 15 – Oct 31 | 6,709 | 935 | 5,774 | 13.94% |
| Test | Nov 15 – Dec 17 | 4,474 | 889 | 3,585 | 19.87% |
| Embargo | Sep 1–14 and Nov 1–14 | 3,982 | — | — | — |

Chronological order and 14-day gaps separate the outcome windows between partitions. The pipeline fits preprocessing on training rows only. Dates, vehicle IDs and future repairs are not inputs. The final test is excluded from initial model/threshold selection. Reproduce the split with [split_data.py](fleet/split_data.py) and inspect `artifacts/splits/split_audit.json`.

### DVC snapshots and rollback

| Version | Contents |
|---|---|
| `history_v1` | January–June history |
| `full_v2` | History plus July–December batches |

```bash
python scripts/rebuild_dataset_versions.py
dvc checkout dataset_versions/history_v1.dvc
```

The reconstruction script uses the original course files to populate the local cache and verify the committed metadata. The historical rollback check matched SHA-256 hashes for all 14 historical files. See [rollback evidence](reports/validation/dataset_rollback.json). No public DVC remote is required or provided. To reconstruct the full snapshot again, use `dvc checkout dataset_versions/full_v2.dvc` after rebuilding the local cache. These are two separately versioned snapshots, not twelve independent monthly DVC versions.

## 4. Models, preprocessing and promotion

Four models were compared: a class-prior DummyClassifier, Logistic Regression, Random Forest and HistGradientBoosting. The fitted Logistic Regression pipeline contains median imputation with missingness indicators, feature standardization and a class-weighted classifier. MLflow stores that fitted pipeline; the API does not refit it.

### Model configurations

| Model | Configuration |
|---|---|
| Dummy baseline | Class prior; default threshold 0.5 |
| Logistic Regression | Median imputer with missing indicators; standard scaler; balanced class weights; maximum 2,000 iterations |
| Random Forest | Median imputer with indicators; 300 trees; max depth 15; min split 10; min leaf 4; balanced subsample weights |
| HistGradientBoosting | Median imputer with indicators; 150 iterations; learning rate 0.08; max 15 leaves; L2 regularization 1.0 |

Random seed 42 is used for the trained classifiers and bootstrap. The tree models do not need standardization. The fitted champion includes both preprocessing and classification, so training and serving use the same transformations. Missingness indicators preserve information about unavailable sensor readings.

### Threshold and promotion policy

The [decision policy](rules.yaml) selects the highest validation F1 subject to recall ≥ 70%. Promotion requires improved F1, a positive lower bound of the paired 95% F1-gain interval, and human approval. The comparison resamples whole vehicles 2,000 times because observations from the same vehicle are correlated. Automatic promotion is disabled. The shared numerical gate in [fleet/promotion.py](fleet/promotion.py) rejects non-finite or invalid confidence-interval evidence and is used by initial selection and monthly challenger decisions. Eligibility is not deployment approval.

F1 balances precision and recall, while the recall floor explicitly prioritizes catching failures. The unconstrained best F1 thresholds missed too many positives for this policy. The bootstrap samples vehicle IDs with replacement and keeps each sampled vehicle's rows together; the same sampled rows are scored by both models. All 2,000 validation replicates were valid. A positive point estimate alone is insufficient for promotion.

**Historical limitation:** these rules were documented retrospectively; the required commitment before examining October and November is not verified. Neither the replay nor this documentation changes that fact.

## 5. Results and decisions

### 5.1 Baseline versus champion (same validation data)

All models are evaluated on the same 6,709 validation rows. The table uses the recall-constrained thresholds for learned models and the default threshold for the dummy baseline.

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---:|---:|---:|---:|---:|---:|
| Dummy baseline | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1394 |
| **Logistic Regression** | 0.5010 | 0.2578 | 0.7091 | **0.3781** | 0.7565 | 0.3302 |
| Random Forest | 0.3065 | 0.2536 | 0.7005 | 0.3724 | 0.7568 | 0.3171 |
| HistGradientBoosting | 0.1080 | 0.2573 | 0.7027 | 0.3767 | 0.7579 | 0.3359 |

ROC-AUC and average precision are threshold-independent. Gradient boosting had slightly higher average precision, but the documented selection objective is constrained F1, not average precision or accuracy. At their unconstrained best-F1 thresholds the learned models had recalls of 58.40%, 57.33% and 53.26% respectively, below the 70% minimum.

| Challenger relative to Logistic Regression | F1 gain | 95% paired CI | Decision |
|---|---:|---|---|
| Random Forest | -0.00573 | [-0.02101, 0.00936] | Retain champion |
| HistGradientBoosting | -0.00138 | [-0.01806, 0.01679] | Retain champion |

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

Confusion matrix:

| Actual / Predicted | No alert | Alert |
|---|---:|---:|
| No unplanned repair | 2,205 (TN) | 1,380 (FP) |
| Unplanned repair | 149 (FN) | 740 (TP) |

The model catches 740 of 889 positive vehicle-days (83.24% recall), but only 740 of its 2,120 alerts correspond to positives (34.91% precision). These are vehicle-days, not 740 distinct repairs or vehicles. Accuracy is not the primary goal: a classifier that predicts no failures on this test set would be about 80.13% accurate but miss every positive. ROC-AUC 0.8057 reflects ranking discrimination; the Brier score and calibration plot show why scores should not be treated as guaranteed probabilities. [Test evidence](reports/validation/final_test_metrics.json).

### Evaluation figures (held-out test)

**Confusion matrix.** Shows the count of correct and incorrect alert decisions.

![Confusion matrix](reports/figures/confusion_matrix.png)

**ROC curve.** Shows sensitivity versus false-positive rate across thresholds.

![ROC curve](reports/figures/roc_curve.png)

**Precision–recall curve.** Shows the trade-off for the minority positive class.

![Precision–recall curve](reports/figures/precision_recall_curve.png)

**Calibration curve.** Compares estimated scores with observed positive fractions.

![Calibration curve](reports/figures/calibration_curve.png)

**Probability distribution.** Shows score distributions and their overlap.

![Probability distribution](reports/figures/probability_distribution.png)

All five were generated by `python -m fleet.plot_evaluation` in the verified 14-stage pipeline. They show the final test evaluation, not a prospective trial or new training run.

### 5.3 Drift and monthly decisions

The aggregate check compares the registered model's training and test features. Its alert rate rose from 34.37% to 47.38% (+13.01 percentage points); daily distance, cargo load and ambient temperature also triggered alerts. Reproduce via `python -m fleet.monitoring`.

Monthly replay uses a separate historical Logistic Regression champion trained Jan 1–May 3, calibrated May 18–Jun 16, and fixed at threshold 0.4924461. On a drift alert it evaluates a fresh HistGradientBoosting challenger trained/calibrated with data available before the corresponding month; both score the same mature-label monthly subset. This does not change the deployed champion. The replay monitors every cleaned telemetry row, including recent rows without mature outcomes. The same point-in-time feature-cleaning function is used for labeled training data and monitoring, and the overlap is checked for feature equality.

Alerts: KS statistic ≥ 0.20, missing-value rate increase ≥ 5 percentage points, or absolute prediction alert-rate change ≥ 10 percentage points. Entirely missing feature distributions also trigger review.

The KS statistic measures the maximum difference between two empirical cumulative distributions (0 means no measured difference; values nearer 1 indicate larger differences). It is a distribution-change alert, not a direct measure of accuracy loss. The replay reference is 17,448 historical training rows and its reference alert rate is 36.28%; this is different from the aggregate check's reference.

| Month | Monitored rows | Unlabeled rows | Mature evaluation rows | Feature alerts (KS statistic) | Alert rate | Change vs ref. (pp) |
|---|---:|---:|---:|---|---:|---:|
| 2025-07 | 4,453 | 0 | 2,480 | Engine temp 0.428; Ambient temp 0.785 | 30.36% | -5.92 |
| 2025-08 | 4,211 | 0 | 2,238 | Engine temp 0.390; Ambient temp 0.757 | 28.45% | -7.84 |
| 2025-09 | 4,320 | 0 | 2,336 | Engine temp 0.357; Ambient temp 0.634 | 37.36% | +1.08 |
| 2025-10 | 4,370 | 0 | 2,421 | Engine temp 0.218; Ambient temp 0.399 | 36.29% | +0.01 |
| 2025-11 | 4,028 | 0 | 2,097 | Distance 0.224; Engine hours 0.203; Cargo 0.358 | 46.65% | +10.36 |
| 2025-12 | 4,371 | 1,924 | 2,447 | Distance 0.213; Cargo 0.356 | 47.43% | +11.14 |

November and December additionally trigger the alert-rate rule. Monitoring counts include all cleaned telemetry. Evaluation uses only rows with outcomes mature by the simulated month-end. December includes 4,371 monitored rows, of which 1,924 have no complete outcome window and 2,447 are eligible for evaluation. All months are from the successfully ingested and cleaned combined dataset; independent historical validation statuses were not logged.

| Month | Champion F1 | Candidate F1 | Candidate recall | F1 gain | 95% CI of gain | Decision |
|---|---:|---:|---:|---:|---|---|
| 2025-07 | 0.4278 | 0.3533 | 72.19% | -0.0744 | [-0.1177, -0.0330] | Retrain; retain |
| 2025-08 | 0.3986 | 0.3091 | 71.19% | -0.0895 | [-0.1249, -0.0532] | Retrain; retain |
| 2025-09 | 0.3410 | 0.3299 | 72.63% | -0.0111 | [-0.0395, 0.0177] | Retrain; retain |
| 2025-10 | 0.4191 | 0.4087 | 71.88% | -0.0103 | [-0.0360, 0.0144] | Retrain; retain |
| 2025-11 | 0.4453 | 0.4526 | 80.39% | +0.0073 | [-0.0154, 0.0294] | Retrain; retain |
| 2025-12 | 0.4896 | 0.5109 | 74.26% | +0.0213 | [-0.0047, 0.0477] | Retrain; retain |

All candidates met the recall floor. July and August candidates were worse with entirely negative gain intervals. September and October had negative point gains and intervals spanning zero. November and December had positive point gains, but the lower confidence bounds remained negative. No candidate passed all three conditions.

### Descriptive workload changes

The following medians are calculated from the saved cleaned, label-eligible feature dataset; missing values are excluded separately for each column. They describe monthly distributions, not causal effects or the fixed reference window used by the KS test.

| Month | Daily distance (km) | Engine hours | Cargo load (%) | Harsh brakes |
|---|---:|---:|---:|---:|
| 2025-07 | 90.30 | 2.96 | 40.00 | 2.00 |
| 2025-08 | 88.90 | 2.94 | 39.00 | 2.00 |
| 2025-09 | 89.50 | 2.94 | 40.00 | 2.00 |
| 2025-10 | 90.90 | 2.96 | 40.00 | 2.00 |
| 2025-11 | 126.30 | 3.92 | 60.00 | 4.00 |
| 2025-12 | 125.60 | 3.88 | 59.00 | 4.00 |

Source: `artifacts/processed/features_dataset.csv` (aggregate statistics only). No individual vehicle records are published.

Interpretation: the temperature distribution changes dominate July–October and are consistent with seasonality, which is not explicitly removed in this implementation. November and December show a different pattern involving vehicle utilization and cargo load, together with a higher alert rate. Drift alone does not demonstrate that retraining improves the champion. The policy is to wait when no drift triggers, investigate/retrain a challenger when drift triggers, and stop/fix invalid data before training; these six replay months all triggered retraining and none qualified for promotion.

November and December candidates improved observed F1 but their confidence intervals crossed zero. All six candidates were rejected by the promotion gate. The July–October temperature alerts may reflect seasonal effects rather than model degradation. December monitoring now covers all cleaned observations; the descriptive workload medians above still refer specifically to label-eligible features.

[Monthly report with feature KS values, mature evaluation row counts, training/calibration dates and promotion conditions](reports/monthly_monitoring.json). This is a retrospective simulation over fully ingested data, not a record of live historical deployment or independent prospective validation. Replay results are not used to replace the final registered model. Each replay is logged in MLflow as one parent run with six nested monthly runs; the report records their IDs, metrics, decisions and the SHA-256 checksum of the actual rule file. This checksum verifies the policy used in this run, not its historical commitment date.

## 6. MLflow, serving and performance

Experiment: `fleet-maintenance-final-project`. Registered model: `FleetMaintenanceModel`. The original local registry produced version 2; the upgraded isolated verification created version 1 in a separate registry (run `ba4cb87d004240a298177f1adc4b7fce`). The actual served version and threshold come from the local `artifacts/reports/deployment_config.json`. MLflow tracks fitted models, validation selection, test metrics, policy and statistical evidence; the local registry version is not a Git version. Open the MLflow UI using Section 1.6, inspect the experiment run, then the registered model and its champion alias. The API loads the configured registered version instead of training at startup. [Original registration evidence](reports/validation/registration_summary.json) · [Upgraded registration evidence](reports/validation/upgrade_registration_summary.json).

| Endpoint | Function |
|---|---|
| `GET /health` | Model and service status, no key required |
| `POST /predict` | One vehicle-day |
| `POST /predict/batch` | 1–500 vehicle-days, body `{"records": [...]}` |

Prediction endpoints require `X-API-Key` (401 for incorrect/missing key; 503 if authentication is not configured). The schema rejects unknown fields, nonfinite readings and negative event counts; selected measurement fields accept null. The caller must supply already-normalized engineered features. See [API code](fleet/api.py).

For an explicit batch example, in terminal 2 with the same local API key:

```bash
python - <<'PY' | curl -s http://127.0.0.1:8000/predict/batch -H "X-API-Key: $FLEET_API_KEY" -H 'Content-Type: application/json' --data-binary @-
import json
row = dict(odometer_km=176000, km_today=95, engine_hours_today=8.5,
           idle_min=45, avg_speed_kmh=42, harsh_brake_count=2,
           harsh_accel_count=1, max_engine_temp_c=98, min_oil_pressure_kpa=210,
           min_battery_v=12.2, min_tire_pressure_kpa=230, fuel_l_per_100km=18.5,
           active_fault_codes=1, cargo_load_pct=65, ambient_temp_c=22, service_age_days=75)
print(json.dumps({"records": [row, dict(row, km_today=125)]}))
PY
```

The service is intentionally bound to localhost. The example contains invented input values, not copied driver or vehicle identities. A missing or incorrect key can be demonstrated by calling a prediction endpoint without `X-API-Key`.

### HTTP timing

100 observations, five repetitions, median total elapsed time:

| Individual requests | One batch request | Observed speedup |
|---:|---:|---:|
| 1.061660 s | 0.016379 s | 64.82× |

[Timing report](reports/serving_latency_comparison.json). This compares two HTTP request modes, not in-process inference with HTTP. The equivalent measured throughputs are approximately 94 and 6,105 rows/s respectively (100 divided by median total time); separate in-process timing is not available. Batching avoids repeated HTTP and validation overhead.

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
| Temporal integrity (9) | [test_temporal_integrity.py](tests/test_temporal_integrity.py) | Label boundaries, mature outcomes, vehicle isolation and future-feature mutation |
| Decision integrity (10) | [test_decision_integrity.py](tests/test_decision_integrity.py) | Initial approval and rejection, recall, confidence bounds and chronological partitions |
| Policy and monitoring (23) | [test_policy_monitoring.py](tests/test_policy_monitoring.py) | Shared gate, boundary conditions, monitoring population, monthly decisions and MLflow logging |

CI installs dependencies, registers a synthetic fixture model and runs the tests. It does not download the raw course data or verify the complete actual-data training pipeline. The isolated local actual-data run provides separate end-to-end evidence. [Workflow](.github/workflows/fleet-project-ci.yml).

- [Green — verified implementation, run #3](https://github.com/mikeyvx18/fleet-maintenance-mlops/actions/runs/49032260066): successful CI at `bb666d9` (55 seconds). This is implementation evidence, not a claim that a later documentation commit has run CI.
- [Green — dedicated repository](https://github.com/mikeyvx18/fleet-maintenance-mlops/actions/runs/49025872390): successful 24-test run on initial migration commit `e239db7`.
- [Green — original development repository](https://github.com/mikeyvx18/mikeyvx18-mlops-course/actions/runs/49019424032): 24 tests passed.
- [Red — original development repository](https://github.com/mikeyvx18/mikeyvx18-mlops-course/actions/runs/49020999486/job/150782352192): controlled failure in an isolated branch, with a synthetic batch missing `km_today`. Validation raised `DataValidationError`; 1 failed, 24 passed. The deliberately failing demonstration is not included in the working submission.

## 8. Limitations, privacy and responsible use

See the [model card](docs/MODEL_CARD.md) and [threat model](docs/threat_model.md).

| Limitation | Consequence / mitigation |
|---|---|
| Synthetic data | Results cannot be generalized to real vehicles without independent validation. |
| Class imbalance and changing prevalence | Positive rate rose from 11.72% in training to 19.87% in test; accuracy alone is misleading. |
| False alarms and missed failures | 1,380 false alarms and 149 missed positive vehicle-days in test; human maintenance review is required. |
| Delayed labels | The latest 14 days cannot be fully evaluated; missing or late repair logs can corrupt outcome labels. |
| Calibration | A risk score is not a guaranteed real-world failure probability. |
| Seasonality | Temperature drift may be expected; no seasonal correction or recurring-year evaluation is implemented. |
| Statistical uncertainty | Repeated observations from 200 vehicles are correlated; clustered bootstrap helps but small gains remain uncertain. |
| Retrospective replay | Not a live monthly deployment; the pre-October/November rule commitment is not verified, and the historical replay cannot repair this requirement. |
| Versioning granularity | Two DVC snapshots, not monthly version history; no public cache remote. |
| API caller trust | Caller supplies engineered features; the service does not reconstruct telemetry history. |
| Security | Local shared key and plain HTTP only; no production TLS, per-user identity or comprehensive security scan. Never expose the demo directly on a public network. |
| Privacy and fairness | Driver identity is excluded; never use the model to judge individual drivers. Subgroup fairness and feature importance have not been quantified. |
| Test coverage | CI uses synthetic fixtures; a separate local actual-data run verifies the full pipeline. Dedicated future-feature mutation, label-boundary and promotion/monitoring tests now pass locally. CI still uses synthetic fixtures. |
| Reproducibility | The isolated verification reused a validated Python environment and course-data copy; performance on another machine has not been established. |

The appropriate use is educational maintenance prioritization with human oversight, not automatic repair decisions, driver performance evaluation or safety certification.

## 9. AI assistance and development history

ChatGPT assisted with implementation, debugging, repository organization, testing and documentation. The project owner executed the local verification commands, managed the repository migration and submission tags, and is responsible for reviewing and explaining the system.

### Presentation

The live demonstration follows Section 1: run the pipeline, inspect validation and registration evidence, demonstrate authenticated serving, then explain the monthly drift and promotion decisions, tests, load-test results and limitations. No separate presentation file has yet been published.

The project was originally developed in [mikeyvx18/mikeyvx18-mlops-course](https://github.com/mikeyvx18/mikeyvx18-mlops-course), then migrated from commit `a0aa44d` into this focused repository. Historical development and CI evidence remain available there. The original implementation was verified at commit `bb666d9`. The subsequent requirements 5 and 9 upgrade adds shared promotion validation, full cleaned-telemetry monitoring and monthly MLflow evidence. The verified final test metrics are unchanged; the historical rule-timing limitation remains.
