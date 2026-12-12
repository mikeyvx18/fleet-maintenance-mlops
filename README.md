# Fleet Maintenance Prediction — MLOps Final Project

## Project Overview

An end-to-end machine learning and MLOps system that predicts
the risk of an unplanned vehicle repair within the next 14 days
using historical fleet telemetry and maintenance records.

The system supports preventive maintenance planning and is
intended as a maintenance screening tool.

## Project Objectives

- Build a reproducible machine learning pipeline.
- Validate and clean fleet telemetry data.
- Prevent data leakage through chronological splitting.
- Compare multiple classification models.
- Optimize the classification threshold.
- Track experiments and register models using MLflow.
- Serve predictions through a secured FastAPI application.
- Automate API testing through GitHub Actions.

## Repository Structure

| Directory | Purpose |
|---|---|
| fleet/ | Machine learning pipeline and API source code |
| scripts/ | Data ingestion and execution scripts |
| tests/ | Data, unit, model and API tests |
| docs/ | Model documentation and responsible use |
| reports/ | Evaluation results and figures |
| examples/ | Example API requests |
| dataset_versions/ | DVC dataset version metadata |
| .github/workflows/ | Automated CI workflows |
| project/ | Official course handouts and local dataset location |
| labs/ | Original MLOps course laboratory work |

## Installation

Python 3.11 is required.

\`\`\`bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
\`\`\`

## Dataset

The project uses synthetic fleet data provided through the
MLOps course materials.

Obtain the Fleet dataset from the original course repository
or instructor-provided materials and place the files in
project/data/, preserving their original names and structure.

Raw datasets are excluded from public GitHub publication.
Original data files must not be modified.

| Dataset Statistic | Value |
|---|---:|
| Vehicles | 200 |
| Cleaned telemetry records | 51,310 |
| Cleaned repair records | 1,157 |
| Labeled records | 49,386 |
| Model features | 16 |
| Positive target rate | 12.99% |

## Data Processing and Leakage Prevention

The pipeline performs ingestion, cleaning, label generation,
feature engineering and chronological data splitting.

Driver names are excluded from model features and must not
be included in logs or public examples.

Chronological splitting and an embargo period are used
to reduce temporal data leakage.

| Split | Records |
|---|---:|
| Training | 34,221 |
| Validation | 6,709 |
| Test | 4,474 |
| Excluded embargo records | 3,982 |

### Data-Cleaning Rules

The ingestion and feature-engineering modules implement
the following dataset-specific cleaning procedures:

| Data Issue | Cleaning Rule |
|---|---|
| Inconsistent vehicle IDs | Normalize and match against vehicle master |
| Invalid dates | Reject invalid observation and repair dates |
| October date format | Parse day-first dates |
| Fahrenheit temperatures | Convert to Celsius |
| Invalid Fahrenheit readings | Set values outside 150-300 F to missing |
| Invalid Celsius readings | Replace -999 and 255 with missing values |
| August-September overlap | Remove repeated August 27-31 observations |
| Exact duplicates | Remove duplicate records |
| Firmware-only duplicates | Remove firmware metadata and deduplicate |
| Conflicting telemetry | Reject conflicting vehicle/date records |
| Duplicate repair IDs | Reject invalid repair dataset |
| Invalid repair status | Require Y or N |
| Negative daily distance | Set to missing |
| Daily distance above 1000 km | Set to missing |
| Odometer decrease above 1000 km | Set to missing using previous observations |
| Sensor sentinel values | Replace -999 with missing values |
| Service age | Calculate days since last service |
| Negative service age | Set to missing |
| Driver identity | Remove driver names and IDs |

Sensor sentinel handling applies to oil pressure, battery
voltage and fuel consumption.

Feature cleaning retains rows and replaces invalid individual
measurements with missing values. Imputation is deferred
to the training-only model pipeline.

Vehicle identifiers and dates are retained for chronological
processing but excluded from model inputs.

Original source datasets are not modified. Cleaned outputs
and validation audit reports are generated separately.

The numerical cleaning limits are dataset-specific rules,
not manufacturer-certified vehicle safety limits.

## Reproducing the ML Pipeline

### 1. Clone the project

    git clone https://github.com/mikeyvx18/fleet-maintenance-mlops.git
    cd fleet-maintenance-mlops

### 2. Obtain the original course datasets

Download the datasets from the instructor's course repository:

https://github.com/MLOps-class/mlops-course-material

Course repository access may be required.

    git clone https://github.com/MLOps-class/mlops-course-material.git ../mlops-course-material
    mkdir -p project/data
    cp -a ../mlops-course-material/project/data/history project/data/
    cp -a ../mlops-course-material/project/data/batches project/data/

Original datasets must remain unchanged.

### 3. Create the Python environment

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip check

### 4. Execute the complete pipeline

    python scripts/run_pipeline.py --approve-initial

This executes all 14 pipeline stages, including dataset
verification, ingestion, training, evaluation, champion
approval, MLflow registration and monitoring.

The pipeline stops on failure and protects existing deployments.

### 5. Execute automated tests

    python -m pytest tests/ -v

Expected result: 24 passed.

### Fresh-Clone Verification Results

Verified on December 12, 2026, using Python 3.11.16 on Linux.

| Verification | Result |
|---|---|
| Dependency installation | Successful |
| Dependency compatibility | No broken requirements |
| Dataset version verification | Passed |
| End-to-end pipeline | 14/14 stages completed |
| Pipeline execution time | 76.96 seconds |
| Automated tests | 24/24 passed |
| Test execution time | 2.65 seconds |
| MLflow registration | Successful |
| Model metrics | Reproduced |

Dependencies were installed in an independent environment.
The corrected pipeline was then executed in a second clean
clone using that environment and the original course datasets.
The local MLflow registry was rebuilt from scratch.

## Dataset Versioning and Rollback

DVC tracks two dataset versions:

- history_v1: January-June historical data.
- full_v2: Historical data and July-December batches.

Verify dataset versions:

    python scripts/rebuild_dataset_versions.py

Restore the historical snapshot:

    dvc checkout dataset_versions/history_v1.dvc

[Rollback evidence](reports/validation/dataset_rollback.json)

## Results and Decisions

### Model Comparison

All models were compared on the same validation dataset.

| Model | F1-score | Average Precision |
|---|---:|---:|
| Dummy baseline | 0.0000 | 0.1394 |
| Logistic Regression | 0.3781 | 0.3302 |
| Random Forest | 0.3724 | 0.3171 |
| HistGradientBoosting | 0.3767 | 0.3359 |

Logistic Regression achieved 70.91% validation recall.

The promotion rule requires minimum recall of 70%,
positive F1 improvement and a positive lower bound
of the paired 95% confidence interval.

Using 2,000 vehicle-cluster bootstrap replicates,
Logistic Regression improved baseline F1 by 0.3781,
with a 95% confidence interval of [0.3309, 0.4220].

Explicit human approval was recorded.
Both challengers failed the promotion gate.
Logistic Regression remains the champion.

The test dataset was excluded from model selection.

The promotion rules were documented retrospectively.
Historical precommit timing has not been verified.

Evidence:

- [Model selection](reports/validation/model_selection.json)
- [Paired comparison](reports/validation/paired_bootstrap_comparison.csv)
- [Challenger decisions](reports/challenger_comparison.json)
- [Promotion rules](rules.yaml)

## Final Test Evaluation

[Evaluation evidence](reports/validation/final_test_metrics.json)

| Metric | Result |
|---|---:|
| Accuracy | 65.82% |
| Balanced Accuracy | 72.37% |
| Precision | 34.91% |
| Recall | 83.24% |
| F1-score | 0.4919 |
| ROC-AUC | 0.8057 |
| Average Precision | 0.5245 |
| Specificity | 61.51% |
| Brier Score | 0.2154 |

### Confusion Matrix

| Outcome | Count |
|---|---:|
| True Positives | 740 |
| True Negatives | 2,205 |
| False Positives | 1,380 |
| False Negatives | 149 |

The model prioritizes recall to identify potential maintenance
risks. However, the considerable number of false positives
requires human review.

## MLflow Experiment Tracking

- Experiment: fleet-maintenance-final-project
- Registered model: FleetMaintenanceModel
- Registered version in the completed local run: 2
- Model URI: models:/FleetMaintenanceModel/2

Launch the local MLflow interface:

\`\`\`bash
mlflow ui --backend-store-uri ./mlruns
\`\`\`

Open http://localhost:5000 in a browser.

The API loads the registered MLflow model directly using
the generated deployment configuration. A fresh registry
starts at version 1.

[MLflow registration evidence](reports/validation/registration_summary.json)

## FastAPI Deployment

After generating the local model and deployment configuration,
set a local API key and start the application.

\`\`\`bash
read -rsp "Enter API key: " FLEET_API_KEY
export FLEET_API_KEY
echo
python -m uvicorn fleet.api:app --host 127.0.0.1 --port 8000
\`\`\`

Interactive API documentation:

http://127.0.0.1:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Model and API health |
| POST | /predict | Single vehicle prediction |
| POST | /predict/batch | Batch vehicle predictions |

Prediction endpoints require an X-API-Key header.

## Automated Testing

\`\`\`bash
python -m pytest tests/ -v
\`\`\`

All 24 tests passed locally using the registered champion.

Tests cover authentication, single and batch predictions,
missing values, invalid inputs and batch size limits.

## Continuous Integration

GitHub Actions is configured to install dependencies,
register a synthetic MLflow model and execute all 24 tests.

The CI workflow does not require the original course dataset.
Synthetic CI artifacts test API functionality rather than
actual model performance.

## Monthly Monitoring and Decisions

| Month | Records | Alerts | Decision |
|---|---:|---:|---|
| July | 4453 | 2 | Wait; investigate temperature drift |
| August | 4211 | 2 | Wait; investigate temperature drift |
| September | 4320 | 2 | Wait; investigate temperature drift |
| October | 4370 | 1 | Wait; investigate ambient temperature |
| November | 4028 | 4 | Wait; investigate usage changes |
| December | 2447 | 4 | Wait; investigate usage changes |

Alert thresholds:

- KS statistic >= 0.20.
- Missing-value increase >= 5 percentage points.
- Prediction alert-rate change >= 10 percentage points.

Both challengers failed the promotion gate.
Logistic Regression remains the champion.

Run monthly monitoring:

    python -m fleet.monitoring --monthly

Evidence:

- [Monthly monitoring](reports/monthly_monitoring.json)
- [Challenger comparison](reports/challenger_comparison.json)
- [Monitoring rules](rules.yaml)

Monitoring is retrospective. Some replay months were
included in champion training. Only label-eligible
records were monitored. New monthly retraining was
not performed.

## Limitations and Responsible Use

- [Model Card](docs/MODEL_CARD.md)
- [Threat Model](docs/threat_model.md)

- The dataset is synthetic and does not establish real-world
  predictive performance.
- False positives can result in unnecessary maintenance reviews.
- False negatives may leave potential repair risks undetected.
- Predictions should support human maintenance decisions.
- The system must not be used to evaluate or penalize drivers.
- Production deployment would require real-world validation,
  monitoring, security controls and periodic model evaluation.

---

## Serving Benchmark

100 records were evaluated over five repetitions.

| Request mode | Median total time |
|---|---:|
| Individual API requests | 1.061660 seconds |
| Batch API request | 0.016379 seconds |
| Batch speedup | 64.82 times |

[Benchmark evidence](reports/serving_latency_comparison.json)

These are local sequential HTTP measurements using
the registered champion, not production load tests.

## Extra: Load Test and Latency Budget

The registered champion was tested using one local
FastAPI serving process and 800 HTTP prediction requests.

The selected latency budget is P95 <= 100 ms
with zero failed requests.

| Concurrent clients | Median (ms) | P95 (ms) | Requests/sec | Budget met |
|---:|---:|---:|---:|---|
| 1 | 9.81 | 15.97 | 94.98 | Yes |
| 2 | 21.59 | 33.19 | 87.08 | Yes |
| 4 | 35.16 | 47.76 | 113.39 | Yes |
| 8 | 62.68 | 87.99 | 123.45 | Yes |
| 16 | 118.38 | 159.91 | 129.72 | No |

All 800 requests succeeded.

The highest observed throughput within the latency
budget was 123.45 requests per second with eight
concurrent clients.

At 16 clients, the P95 latency exceeded the budget.

To reproduce, start the API with one worker and set
the matching FLEET_API_KEY in the benchmark terminal.

    python -m fleet.benchmark_serving --load-test

[Load test evidence](reports/load_test_results.json)

[Benchmark implementation](fleet/benchmark_serving.py)

These measurements represent short local tests,
not guaranteed sustained production capacity.

## Model Evaluation Evidence

- [Model selection](reports/validation/model_selection.json)
- [Paired bootstrap comparison](reports/validation/paired_bootstrap_comparison.csv)
- [Bootstrap metadata](reports/validation/paired_bootstrap_metadata.json)
- [Final test metrics](reports/validation/final_test_metrics.json)

Logistic Regression is the approved champion.

## AI Assistance Disclosure

ChatGPT was used to assist with implementation, debugging,
repository organization, testing and documentation.
The project owner is responsible for understanding,
reviewing and verifying the submitted work.

## Original Course Repository Information

# MLOps Course — Materials Template

This is the **template repository** for the MLOps course. Each student clicks
**"Use this template"** on this repo's GitHub page to create their own
independent copy (with a clean history) — that copy is where you'll do all of
your work this semester. See the Week 1 Lab Student Handout for the full
step-by-step walkthrough of cloning and configuring your copy.

## How this repo is used

- **New weekly lab starter files** are added to this repo (`MLOps-class/mlops-course-material`)
  before each lab session.
- Your personal copy has this repo configured as a remote named `upstream`
  (set up in the Week 1 lab). To pull each new week's starter files into your
  own repo:

  ```
  git fetch upstream
  git merge upstream/main
  ```

- You do your actual lab work on a branch, then open a pull request into your
  own `main` branch — the same PR workflow practiced (twice) in Week 1.

## Repo structure

| Path | Purpose |
|---|---|
| `README.md` | This file — course overview and setup instructions |
| `environment/requirements.txt` | Pinned Python dependencies for the course |
| `docker/` | Dockerfile & docker-compose.yml — used starting Week 8 |
| `labs/week01-setup … week16-capstone/` | One folder per week — starter files plus your work |
| `src/` | Shared code you build up across the semester |
| `data/` | Local datasets — gitignored; DVC-tracked starting Week 5 |
| `.github/workflows/` | CI/CD pipelines — added in Week 10 |
| `.gitignore`, `.env.example` | Standard repo hygiene files |

## Getting started

Follow the **Week 1 Lab Student Handout** — it covers dev environment setup
(Python 3.11 + venv), Git/GitHub configuration, and cloning your copy of this
repo, in order, step by step.

## GitHub Actions CI Evidence

The Fleet MLOps CI workflow runs data validation,
model, preprocessing, API and security tests.

| CI Run | Result | Evidence |
|---|---|---|
| Green | 24 tests passed | [Successful CI run](https://github.com/mikeyvx18/mikeyvx18-mlops-course/actions/runs/49019424032) |
| Red | 1 failed, 24 passed | [Invalid batch rejection](https://github.com/mikeyvx18/mikeyvx18-mlops-course/actions/runs/49020999486/job/150782352192) |

The red run was a controlled validation demonstration
on the isolated fleet-validation-demo branch.
A synthetic telemetry batch deliberately omitted the
required km_today column. The ingestion system raised
DataValidationError and CI exited with code 1.

The demonstration test is not included in the working
project branch. No original datasets were modified.

## Project Development History

This dedicated repository was created to provide a focused,
easy-to-navigate final project submission.

The project was originally developed, tested and verified in
the following course repository:

https://github.com/mikeyvx18/mikeyvx18-mlops-course

The implementation was migrated from commit `a0aa44d`.
Original development history and historical CI evidence
remain available in the course repository.

### Dedicated Repository CI Verification

- [Successful CI run — dedicated repository](https://github.com/mikeyvx18/fleet-maintenance-mlops/actions/runs/49025872390)
- Commit: `e239db7`
- Status: Passed
- Duration: 1 minute 12 seconds

The original red and green CI runs remain linked above
as historical development and validation evidence.

### Dedicated Repository Fresh-Clone Verification

Verified on December 12, 2026, from a fresh GitHub clone.

| Verification | Result |
|---|---|
| Pipeline stages | 14/14 passed |
| Pipeline execution time | 87.98 seconds |
| Automated tests | 24/24 passed |
| Test execution time | 4.35 seconds |
| Champion model | Logistic Regression |
| Test recall | 83.24% |
| Test ROC-AUC | 0.8057 |
| MLflow registered version | 1 |

Verification reused the previously validated Python 3.11
environment and original local copies of the course datasets.
Three nonfatal dependency deprecation warnings were observed.
