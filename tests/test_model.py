import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils.validation import check_is_fitted

from fleet.api import (
    model,
    FEATURES,
    DECISION_THRESHOLD,
)


def sample_features():
    return pd.DataFrame(
        [[1.0] * len(FEATURES),
         [2.0] * len(FEATURES)],
        columns=FEATURES
    )


def test_model_is_fitted():
    check_is_fitted(model)


def test_shared_preprocessing_pipeline():
    assert isinstance(model, Pipeline)

    assert any(
        isinstance(step, SimpleImputer)
        for _, step in model.steps
    )


def test_model_feature_schema():
    assert len(FEATURES) == 16
    assert list(model.feature_names_in_) == FEATURES


def test_personal_information_excluded():
    forbidden = {
        "driver_id",
        "driver_name",
        "vehicle_id",
        "firmware_version",
        "target_unplanned_repair_14d",
    }

    assert forbidden.isdisjoint(FEATURES)


def test_probability_output():
    probabilities = model.predict_proba(sample_features())

    assert list(model.classes_) == [0, 1]
    assert probabilities.shape == (2, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) &
            (probabilities <= 1)).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        [1.0, 1.0]
    )


def test_model_handles_missing_values():
    frame = sample_features()
    frame.loc[0, "min_oil_pressure_kpa"] = np.nan

    probabilities = model.predict_proba(frame)

    assert np.isfinite(probabilities).all()


def test_deterministic_predictions():
    frame = sample_features()

    np.testing.assert_allclose(
        model.predict_proba(frame),
        model.predict_proba(frame)
    )


def test_valid_decision_threshold():
    assert 0 <= DECISION_THRESHOLD <= 1
