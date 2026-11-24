"""Data cleaning, target normalisation and sklearn preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import DatasetError
from .utils import (
    POSITIVE_LABEL,
    NEGATIVE_LABEL,
    RANDOM_SEED,
    RAW_TARGET_MAP,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass
class CleaningReport:
    """Auditable record of every preprocessing decision applied to the data."""

    initial_shape: tuple[int, int]
    final_shape: tuple[int, int] = (0, 0)
    dropped_duplicate_rows: int = 0
    dropped_invalid_target_rows: int = 0
    coerced_non_numeric_cells: int = 0
    imputed_missing_cells: int = 0
    feature_columns: list[str] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "initial_shape": list(self.initial_shape),
            "final_shape": list(self.final_shape),
            "dropped_duplicate_rows": self.dropped_duplicate_rows,
            "dropped_invalid_target_rows": self.dropped_invalid_target_rows,
            "coerced_non_numeric_cells": self.coerced_non_numeric_cells,
            "imputed_missing_cells": self.imputed_missing_cells,
            "feature_columns": self.feature_columns,
            "class_counts": self.class_counts,
            "notes": self.notes,
        }


def normalise_target(series: pd.Series) -> pd.Series:
    """Map the raw target to binary 1=Buggy / 0=Non-Buggy.

    Returns a Series of ``np.nan`` for unrecognised labels so the caller can
    decide how to handle them explicitly.
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.where(series.isin([0, 1])).astype("float64")

    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(RAW_TARGET_MAP).astype("float64")


def get_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return all columns except the target, preserving original order."""
    return [column for column in frame.columns if column != TARGET_COLUMN]


def clean_dataset(
    frame: pd.DataFrame,
    *,
    drop_duplicates: bool = True,
    drop_invalid_target: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean the raw KC1 frame and return ``(clean_frame, report)``.

    Decisions are deliberately explicit and recorded in *report*:

    * Metric columns are coerced to numeric; any non-numeric value becomes NaN
      and is imputed inside the model pipeline (never before the split).
    * Exact duplicate rows are removed (they leak identical records across
      train/test splits and inflate optimistic performance estimates).
    * Rows whose target label cannot be mapped to Buggy/Non-Buggy are removed.
    * The raw CSV is never modified on disk.
    """
    if TARGET_COLUMN not in frame.columns:
        raise DatasetError(f"Target column '{TARGET_COLUMN}' is missing.")

    report = CleaningReport(initial_shape=(int(frame.shape[0]), int(frame.shape[1])))
    data = frame.copy()
    features = get_feature_columns(data)
    report.feature_columns = features

    # Track non-numeric cells before coercion.
    before_na = int(data[features].isna().sum().sum())
    coerced = 0
    for column in features:
        numeric = pd.to_numeric(data[column], errors="coerce")
        coerced += int(numeric.isna().sum() - data[column].isna().sum())
        data[column] = numeric
    after_na = int(data[features].isna().sum().sum())
    report.coerced_non_numeric_cells = max(coerced, 0)
    report.imputed_missing_cells = after_na
    if after_na:
        report.notes.append(
            f"{after_na} metric cell(s) are missing and will be median-imputed "
            "inside the model pipeline (fit on training data only)."
        )

    # Normalise target.
    target = normalise_target(data[TARGET_COLUMN])
    invalid_target = target.isna()
    report.dropped_invalid_target_rows = int(invalid_target.sum())
    if drop_invalid_target and invalid_target.any():
        data = data.loc[~invalid_target].copy()
        target = target.loc[~invalid_target]
        report.notes.append(
            f"Removed {int(invalid_target.sum())} row(s) with an unrecognised target."
        )
    data[TARGET_COLUMN] = target.astype(int)

    # Exact duplicate removal.
    duplicate_mask = data.duplicated(keep="first")
    report.dropped_duplicate_rows = int(duplicate_mask.sum())
    if drop_duplicates and duplicate_mask.any():
        data = data.loc[~duplicate_mask].copy()
        report.notes.append(
            f"Removed {int(duplicate_mask.sum())} exact duplicate row(s) to avoid "
            "identical modules appearing in both train and test splits."
        )

    data = data.reset_index(drop=True)
    report.final_shape = (int(data.shape[0]), int(data.shape[1]))
    counts = data[TARGET_COLUMN].value_counts()
    report.class_counts = {
        POSITIVE_LABEL: int(counts.get(1, 0)),
        NEGATIVE_LABEL: int(counts.get(0, 0)),
    }
    report.notes.append(
        "No row identifier is used as a predictive feature: all 21 KC1 metrics "
        "are genuine software measurements."
    )
    return data, report


def build_preprocessor() -> Pipeline:
    """Build the preprocessing pipeline shared by Decision Tree and Random Forest.

    Median imputation is robust to the heavy right-skew of Halstead metrics.
    Scaling is kept for pipeline completeness; it does not change tree splits
    but keeps the pipeline compatible with other estimators.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )


def split_data(
    frame: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 split, performed before any resampling or tuning."""
    features = frame[get_feature_columns(frame)]
    target = frame[TARGET_COLUMN]
    return train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )
