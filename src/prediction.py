"""Loading saved model pipelines and making validated single/batch predictions."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from .risk_analysis import annotate_predictions
from .utils import MODELS_DIR, TARGET_COLUMN, map_label

MODEL_FILES = {
    "decision_tree": MODELS_DIR / "decision_tree.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
}


class PredictionValidationError(ValueError):
    """Raised when an uploaded prediction dataset is unusable."""


def load_model(name: str = "random_forest"):
    """Load a saved model pipeline from disk (no retraining)."""
    if name not in MODEL_FILES:
        raise PredictionValidationError(
            f"Unknown model '{name}'. Choose from: {', '.join(MODEL_FILES)}."
        )
    path = MODEL_FILES[name]
    if not path.exists():
        raise PredictionValidationError(
            f"Model file '{path}' is missing. Run training first: "
            "python -m src.train"
        )
    return joblib.load(path)


def load_feature_names() -> list[str]:
    """Read the exact feature names the models were trained on."""
    import json

    metadata_path = MODELS_DIR / "model_metadata.json"
    if not metadata_path.exists():
        raise PredictionValidationError(
            "Model metadata is missing. Run the training pipeline first."
        )
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    features = metadata.get("features")
    if not features:
        raise PredictionValidationError(
            "Feature names are not recorded in model_metadata.json. "
            "Re-run training."
        )
    return list(features)


def validate_prediction_data(
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    strict_missing: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalise an uploaded metric table.

    Returns ``(features_in_training_order, warnings)``.

    Raises ``PredictionValidationError`` with understandable messages for:
    empty input, missing required columns, non-numeric metric values, the
    target column being supplied as an input, and (optionally) missing values.
    """
    warnings: list[str] = []
    if frame is None or not isinstance(frame, pd.DataFrame):
        raise PredictionValidationError("No data was provided.")
    if frame.empty:
        raise PredictionValidationError("The uploaded file contains no data rows.")

    if TARGET_COLUMN in frame.columns:
        raise PredictionValidationError(
            f"Column '{TARGET_COLUMN}' is the target label and must not be used "
            "as an input feature. Remove it before prediction."
        )

    missing_columns = [column for column in feature_names if column not in frame.columns]
    if missing_columns:
        raise PredictionValidationError(
            "Missing required metric column(s): "
            + ", ".join(missing_columns)
            + f". The model requires exactly these {len(feature_names)} features."
        )

    features = frame[feature_names].copy()

    # Numeric validation -----------------------------------------------------
    non_numeric_columns: list[str] = []
    for column in feature_names:
        converted = pd.to_numeric(features[column], errors="coerce")
        # A cell is truly invalid when the original value was not missing but
        # still could not be converted to a number.
        invalid = features[column].notna() & converted.isna()
        # Missing cells are checked separately below; only non-missing,
        # non-convertible values are rejected here.
        if invalid.any():
            non_numeric_columns.append(f"{column} ({int(invalid.sum())} cell(s))")
        features[column] = converted

    if non_numeric_columns:
        raise PredictionValidationError(
            "Non-numeric metric value(s) found in: "
            + ", ".join(non_numeric_columns)
            + ". All software metrics must be numeric."
        )

    negative_counts = {
        column: int((features[column] < 0).sum())
        for column in feature_names
        if (features[column] < 0).any()
    }
    if negative_counts:
        warnings.append(
            "Negative metric value(s) found in: "
            + ", ".join(f"{column} ({count})" for column, count in negative_counts.items())
            + ". NASA KC1 software metrics are normally non-negative; "
            "predictions for this row may be unreliable."
        )

    missing_count = int(features.isna().sum().sum())
    if missing_count:
        columns_with_missing = [
            f"{c} ({int(n)})" for c, n in features.isna().sum().items() if n > 0
        ]
        message = (
            f"Found {missing_count} missing metric value(s) in: "
            + ", ".join(columns_with_missing)
            + ". "
        )
        if strict_missing:
            raise PredictionValidationError(
                message
                + "Fill them with valid numbers, or enable median imputation in the app."
            )
        warnings.append(
            message + "Median imputation (fit on training data) was applied by the model pipeline."
        )

    if np.isinf(features.to_numpy(dtype="float64")).any():
        raise PredictionValidationError(
            "Infinite values are not valid software metrics. Replace them with finite numbers."
        )

    return features, warnings


def _module_identifiers(frame: pd.DataFrame) -> list[str]:
    """Prefer an explicit identifier column, otherwise use row numbers."""
    for candidate in ("module_id", "module", "id", "name", "file"):
        if candidate in frame.columns:
            return [f"{candidate}={value}" for value in frame[candidate].astype(str)]
    return [f"ROW-{i + 1:04d}" for i in range(len(frame))]


def predict_batch(
    model,
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    strict_missing: bool = True,
    thresholds: dict[str, float] | None = None,
    identifier_column: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Predict every valid module in a CSV and return annotated results."""
    features, warnings = validate_prediction_data(
        frame, feature_names, strict_missing=strict_missing
    )

    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    if identifier_column and identifier_column in frame.columns:
        identifiers = [f"{identifier_column}={v}" for v in frame[identifier_column].astype(str)]
    else:
        identifiers = _module_identifiers(frame)

    output = pd.DataFrame(
        {
            "module": identifiers,
            "prediction": [map_label(value) for value in predictions],
            "buggy_probability": np.round(probabilities, 6),
        }
    )
    annotated = annotate_predictions(output, thresholds=thresholds)
    return annotated, warnings


def predict_single(
    model,
    values: dict[str, float],
    feature_names: list[str],
    *,
    thresholds: dict[str, float] | None = None,
) -> dict[str, object]:
    """Predict one manually entered module and return a result dictionary."""
    missing = [column for column in feature_names if column not in values]
    if missing:
        raise PredictionValidationError(
            f"Missing metric value(s) for: {', '.join(missing)}."
        )
    row = pd.DataFrame([{column: values[column] for column in feature_names}])
    features, warnings = validate_prediction_data(
        row, feature_names, strict_missing=True
    )
    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= 0.5)
    annotated = annotate_predictions(
        pd.DataFrame(
            {
                "module": ["MANUAL-INPUT"],
                "prediction": [map_label(prediction)],
                "buggy_probability": [round(probability, 6)],
            }
        ),
        thresholds=thresholds,
    )
    result = annotated.iloc[0].to_dict()
    result["warnings"] = warnings
    return result
