# Fleet Maintenance API — Threat Model

## Protected Assets

- Fleet telemetry and maintenance records.
- Trained model artifacts.
- MLflow experiment records.
- API authentication credentials.
- Prediction results.

## Threats and Mitigation Measures

| Threat | Mitigation | Status |
|---|---|---|
| Unauthorized API access | API key authentication | Implemented |
| Malformed inputs | Pydantic input validation | Implemented |
| Unexpected personal data | Reject unknown input fields | Implemented |
| Oversized batches | Maximum 500 records per request | Implemented |
| Data corruption | Ingestion validation and cleaning | Implemented |
| Temporal data leakage | Chronological splitting and embargo | Implemented |
| Secret exposure | Environment variables and Git exclusions | Configured |
| Data drift | Feature distribution monitoring | Implemented on demand |
| Model degradation | Evaluation using new labeled data | Recommended |
| Excessive API requests | Rate limiting | Recommended |
| Network interception | HTTPS encryption | Recommended |
| False maintenance alerts | Qualified human review | Required |

## Data Privacy

Raw course datasets must not be published.
Driver names must not appear in model inputs, logs,
or public examples.

Predictions must not be used to evaluate drivers
or make employment decisions.

## Incident Response

1. Identify unexpected predictions or security incidents.
2. Investigate affected data and model behavior.
3. Restrict API access if necessary.
4. Correct the identified issue.
5. Validate the model before resuming operation.

## Deployment Limitations

The current implementation is an educational prototype.
API key authentication and input validation are implemented,
but production-grade security requires additional controls.

A continuously scheduled production monitoring service
is not claimed as implemented.

## Additional Security Risks

| Threat | Defense | Status |
|---|---|---|
| Model theft | Local-only registry and restricted API access | Partial |
| Poisoned training data | Schema checks, duplicate validation and DVC snapshots | Implemented |
| Leaked API key | Environment variables; revoke and replace compromised keys | Partial |
| Unsafe model promotion | Statistical promotion gate and explicit human approval | Implemented |
| Unauthorized model replacement | Load the exact registered MLflow version | Implemented |

## Monitoring and Response Rules

- KS statistic >= 0.20: investigate feature drift.
- Missing-value increase >= 5 percentage points: investigate data quality.
- Alert-rate change >= 10 percentage points: investigate model behavior.
- Invalid data: correct the data before processing.
- Failed challenger promotion: retain the champion.

Monitoring and promotion thresholds are defined in rules.yaml.

Both validation challengers and all six monthly replay challengers failed the promotion gate.
Logistic Regression remains the approved champion.

DVC supports local dataset rollback. API authentication,
input validation and model behavior are covered by automated tests.

Production-grade access controls, encryption, rate limiting
and automatic monitoring are not implemented.

## Supporting Evidence

- [Monitoring rules](../rules.yaml)
- [Monthly monitoring](../reports/monthly_monitoring.json)
- [Challenger comparison](../reports/challenger_comparison.json)
- [Dataset rollback](../reports/validation/dataset_rollback.json)
- [Automated tests](../tests/)
