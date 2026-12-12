import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42
TARGET = "target_unplanned_repair_14d"

PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_DIR / "artifacts" / "splits"
MODEL_DIR = PROJECT_DIR / "artifacts" / "models"
REPORT_DIR = PROJECT_DIR / "artifacts" / "reports"



# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------


def build_models():
    """Create fresh, unfitted model pipelines."""
    return {
        "dummy_baseline": DummyClassifier(
            strategy="prior"
        ),

        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "random_forest": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=RANDOM_STATE
            ))
        ])
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLIT_DIR / "train.csv")
    validation_df = pd.read_csv(SPLIT_DIR / "validation.csv")

    excluded_columns = {"date", "vehicle_id", TARGET}
    feature_columns = [
        column for column in train_df.columns
        if column not in excluded_columns
    ]

    X_train = train_df[feature_columns].copy()
    y_train = train_df[TARGET].astype(int)

    X_validation = validation_df[feature_columns].copy()
    y_validation = validation_df[TARGET].astype(int)

    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError("Training and validation features do not match.")

    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Both partitions must contain both target classes.")

    if not all(pd.api.types.is_numeric_dtype(X_train[c]) for c in feature_columns):
        raise ValueError("All model features must be numeric.")

    print("=" * 65)
    print("FLEET MAINTENANCE PREDICTION - MODEL TRAINING")
    print("=" * 65)

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Training positive rate: {y_train.mean():.2%}")
    print(f"Validation positive rate: {y_validation.mean():.2%}")


    # --------------------------------------------------
    # DEFINE MODELS
    # --------------------------------------------------

    models = build_models()


    # --------------------------------------------------
    # TRAIN AND EVALUATE
    # --------------------------------------------------

    results = []
    prediction_output = validation_df[
        ["date", "vehicle_id", TARGET]
    ].copy()

    for model_name, model in models.items():

        print("\n" + "-" * 65)
        print(f"TRAINING: {model_name}")
        print("-" * 65)

        # Fit exclusively on training data.
        model.fit(X_train, y_train)

        # Evaluate exclusively on validation data.
        probabilities = model.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= 0.50).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        ).ravel()

        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_validation, predictions),
            "precision": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_validation, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_validation, probabilities),
            "average_precision": average_precision_score(
                y_validation, probabilities
            ),
            "brier_score": brier_score_loss(
                y_validation, probabilities
            ),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "threshold": 0.50
        }

        results.append(metrics)

        # Save each trained pipeline.
        model_path = MODEL_DIR / f"{model_name}.joblib"
        joblib.dump(model, model_path)

        # Save validation probabilities for later threshold analysis.
        prediction_output[f"{model_name}_probability"] = probabilities

        print(f"Accuracy:          {metrics['accuracy']:.4f}")
        print(f"Precision:         {metrics['precision']:.4f}")
        print(f"Recall:            {metrics['recall']:.4f}")
        print(f"F1:                {metrics['f1']:.4f}")
        print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")
        print(f"Average precision: {metrics['average_precision']:.4f}")
        print(f"Brier score:       {metrics['brier_score']:.4f}")
        print(f"Confusion matrix:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        print(f"Saved model: {model_path}")


    # --------------------------------------------------
    # SAVE COMPARISON RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="average_precision",
        ascending=False
    ).reset_index(drop=True)

    metrics_path = REPORT_DIR / "validation_model_comparison.csv"
    results_df.to_csv(metrics_path, index=False)

    predictions_path = REPORT_DIR / "validation_predictions.csv"
    prediction_output.to_csv(predictions_path, index=False)


    # --------------------------------------------------
    # SAVE TRAINING METADATA
    # --------------------------------------------------

    metadata = {
        "status": "success",
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "feature_count": int(len(feature_columns)),
        "features": feature_columns,
        "excluded_columns": sorted(excluded_columns),
        "threshold_used_for_initial_comparison": 0.50,
        "model_selection_metric": "average_precision",
        "test_data_used": False,
        "models_trained": list(models.keys())
    }

    metadata_path = REPORT_DIR / "training_metadata.json"

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)


    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 65)

    print(
        results_df[
            [
                "model",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
                "brier_score"
            ]
        ].to_string(index=False)
    )

    print("\nBest initial model by average precision:")
    print(results_df.iloc[0]["model"])

    print("\nSaved validation metrics:", metrics_path)
    print("Saved validation predictions:", predictions_path)
    print("Saved training metadata:", metadata_path)

    print("\nMODEL TRAINING AND VALIDATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
