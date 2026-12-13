# Fleet Maintenance Prediction — Model Card

## Model
- Champion: Logistic Regression.
- Registered model: FleetMaintenanceModel.
- Local registered version: 1 in the upgraded verification registry (original registry: 2).
- Prediction horizon: 14 days.
- Decision threshold: 0.5010293000922861.
- Input features: 16.

## Intended Use
Supports fleet maintenance teams in identifying vehicles
requiring further maintenance review. Not intended for
autonomous safety decisions or driver evaluation.

## Training Data
Synthetic course data from January-December 2025.
Includes 200 vehicles, 51,310 cleaned telemetry records
and 49,386 labeled observations.

Chronological splits:
- Training: 34,221 records.
- Validation: 6,709 records.
- Test: 4,474 records.

Invalid measurements, duplicates, inconsistent IDs
and temperature units are handled during preprocessing.

## Performance

| Metric | Result |
|---|---:|
| Baseline validation F1 | 0.0000 |
| Champion validation F1 | 0.3781 |
| Champion validation recall | 70.91% |
| Test precision | 34.91% |
| Test recall | 83.24% |
| Test F1 | 0.4919 |
| Test ROC-AUC | 0.8057 |

Paired bootstrap F1 improvement over baseline:
0.3781, with 95% CI [0.3309, 0.4220].

See [evaluation evidence](../reports/validation/).

## Privacy and Fairness
Driver names and identifiers are excluded from model inputs.
Vehicle identifiers are used for processing, not prediction.

Different vehicle types, depots and operating conditions
may experience unequal error rates. Feature exclusions
were checked, but subgroup fairness was not evaluated.

## Limitations
Synthetic data does not establish real-world performance.
False positives and missed repairs remain possible.
Predictions require qualified human review.

## Monitoring and Promotion
- KS drift threshold: 0.20.
- Missing-rate increase: 5 percentage points.
- Alert-rate change: 10 percentage points.

Both initial validation challengers and all six monthly replay challengers failed the promotion gate. Logistic Regression was retained. Monitoring covers all cleaned telemetry; evaluation uses mature labels only. Monthly decisions and policy checksum are logged in MLflow.

Monitoring and promotion rules were documented
retrospectively. The retrospective replay trains monthly challengers but does not claim live historical operation or automatic deployment.

See [rules](../rules.yaml) and [threat model](threat_model.md).
