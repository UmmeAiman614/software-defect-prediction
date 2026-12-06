"""Training of the Decision Tree baseline and the tuned Random Forest model."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, precision_recall_fscore_support, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import build_preprocessor
from .utils import (
    CV_FOLDS,
    EVALUATION_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    ensure_directories,
    save_json,
)

# Hyperparameters are chosen on the TRAINING set with 5-fold stratified CV.
# Rationale documented in README.md:
#   * class_weight='balanced' counters the ~15% Buggy class without resampling.
#   * n_estimators 200/400: enough trees to stabilise probabilities, modest cost.
#   * max_depth None/20: limit depth optionally to control overfitting.
#   * min_samples_leaf 1/3: regularisation on tiny leaves.
#   * max_features sqrt/0.5: decorrelate trees, standard RF practice.
RANDOM_FOREST_PARAM_GRID: dict[str, list[Any]] = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [None, 20],
    "model__min_samples_leaf": [1, 3],
    "model__max_features": ["sqrt", 0.5],
}

DECISION_TREE_PARAMS: dict[str, Any] = {
    "criterion": "gini",
    "max_depth": 10,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
}


def _make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def _cv_scores(pipeline, X_train, y_train) -> dict[str, Any]:
    """Compute 5-fold CV metrics on training data only."""
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            lambda yt, yp: precision_recall_fscore_support(
                yt, yp, pos_label=1, average="binary", zero_division=0
            )[0]
        ),
        "recall": make_scorer(
            lambda yt, yp: precision_recall_fscore_support(
                yt, yp, pos_label=1, average="binary", zero_division=0
            )[1]
        ),
        "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
        "roc_auc": "roc_auc",
    }
    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=_make_cv(),
        scoring=scoring,
        n_jobs=-1,
        return_train_score=True,
    )
    summary: dict[str, Any] = {}
    for key, values in results.items():
        if key.startswith(("test_", "train_")):
            summary[key] = {
                "mean": round(float(np.mean(values)), 6),
                "std": round(float(np.std(values)), 6),
            }
    summary["n_splits"] = CV_FOLDS
    return summary


def train_decision_tree(X_train, y_train) -> tuple[Any, dict[str, Any]]:
    """Fit the baseline Decision Tree pipeline and return it with CV results."""
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", DecisionTreeClassifier(**DECISION_TREE_PARAMS)),
        ]
    )
    start = time.perf_counter()
    cv_summary = _cv_scores(pipeline, X_train, y_train)
    pipeline.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    metadata = {
        "model_type": "DecisionTreeClassifier",
        "parameters": DECISION_TREE_PARAMS,
        "cv": cv_summary,
        "fit_seconds": round(elapsed, 3),
        "note": "Baseline. Hyperparameters fixed a priori; CV used only for reporting.",
    }
    return pipeline, metadata


def train_random_forest(X_train, y_train) -> tuple[Any, dict[str, Any]]:
    """Tune and fit the Random Forest pipeline using training data only."""
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=RANDOM_FOREST_PARAM_GRID,
        scoring=make_scorer(f1_score, pos_label=1, zero_division=0),
        cv=_make_cv(),
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        verbose=1,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    # Training-fold CV summary of the best estimator (not the test set).
    cv_summary = _cv_scores(search.best_estimator_, X_train, y_train)

    # Compact view of all grid results for the README / viva.
    candidates = []
    for params, mean, train_score, std in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["mean_train_score"],
        search.cv_results_["std_test_score"],
    ):
        candidates.append(
            {
                "parameters": {k.replace("model__", ""): v for k, v in params.items()},
                "cv_f1_mean": round(float(mean), 6),
                "cv_f1_std": round(float(std), 6),
                "train_f1_mean": round(float(train_score), 6),
            }
        )
    candidates.sort(key=lambda item: item["cv_f1_mean"], reverse=True)

    metadata = {
        "model_type": "RandomForestClassifier",
        "best_parameters": {
            k.replace("model__", ""): v for k, v in search.best_params_.items()
        },
        "best_cv_f1": round(float(search.best_score_), 6),
        "cv": cv_summary,
        "grid_search_seconds": round(elapsed, 3),
        "n_candidates": int(len(candidates)),
        "all_candidates": candidates,
        "note": (
            "Hyperparameters tuned with 5-fold stratified CV on training data "
            "only; the final test set was not used for tuning or thresholds."
        ),
    }
    return search.best_estimator_, metadata


def train_and_save_models(X_train, y_train) -> dict[str, Any]:
    """Train both models, persist pipelines and metadata, return metadata."""
    import joblib

    ensure_directories()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[train] Training Decision Tree baseline ...")
    dt_model, dt_meta = train_decision_tree(X_train, y_train)
    joblib.dump(dt_model, MODELS_DIR / "decision_tree.joblib")
    print(f"[train] Saved decision_tree.joblib (CV F1={dt_meta['cv']['test_f1']['mean']:.4f})")

    print("[train] Tuning Random Forest with 5-fold CV (training data only) ...")
    rf_model, rf_meta = train_random_forest(X_train, y_train)
    joblib.dump(rf_model, MODELS_DIR / "random_forest.joblib")
    print(f"[train] Saved random_forest.joblib (best CV F1={rf_meta['best_cv_f1']:.4f})")

    metadata = {"decision_tree": dt_meta, "random_forest": rf_meta}
    save_json(metadata, MODEL_METADATA_PATH)
    print(f"[train] Saved metadata to {MODEL_METADATA_PATH}")
    return metadata


def run_pipeline() -> dict[str, Any]:
    """Full reproducible offline pipeline: load, clean, EDA, split, train, evaluate."""
    import joblib

    from .data_loader import inspect_dataset, load_raw_data, summarise_target
    from .eda import generate_eda_artifacts
    from .evaluate import evaluate_models
    from .preprocessing import clean_dataset, split_data
    from .utils import PROCESSED_DATASET_PATH, ensure_directories

    ensure_directories()
    print("[pipeline] Loading raw NASA KC1 dataset ...")
    raw = load_raw_data()
    raw_info = inspect_dataset(raw)
    print(f"[pipeline] Raw shape: {raw_info['shape']}")
    print(f"[pipeline] Raw target summary: {summarise_target(raw)}")

    print("[pipeline] Cleaning and normalising target ...")
    cleaned, cleaning_report = clean_dataset(raw)
    cleaned.to_csv(PROCESSED_DATASET_PATH, index=False)
    save_json(cleaning_report.as_dict(), EVALUATION_DIR / "cleaning_report.json")
    print(f"[pipeline] Cleaned shape: {cleaned.shape}; {cleaning_report.class_counts}")

    print("[pipeline] Generating EDA figures and statistics ...")
    eda_summary = generate_eda_artifacts(cleaned)
    print(f"[pipeline] EDA figures: {list(eda_summary['figures'].values())}")

    X_train, X_test, y_train, y_test = split_data(cleaned)
    print(f"[pipeline] Stratified split -> train={len(X_train)}, test={len(X_test)}")

    metadata = train_and_save_models(X_train, y_train)

    # Record the exact feature order so the app can validate uploads strictly.
    metadata["features"] = list(X_train.columns)
    metadata["dataset"] = {
        "rows_raw": raw_info["shape"]["rows"],
        "rows_cleaned": int(cleaned.shape[0]),
        "n_features": len(X_train.columns),
        "class_counts": cleaning_report.class_counts,
        "test_rows": int(len(X_test)),
        "train_rows": int(len(X_train)),
    }
    save_json(metadata, MODEL_METADATA_PATH)

    print("[pipeline] Final one-shot evaluation on the held-out test set ...")
    models = {
        "decision_tree": joblib.load(MODELS_DIR / "decision_tree.joblib"),
        "random_forest": joblib.load(MODELS_DIR / "random_forest.joblib"),
    }
    evaluate_models(models, X_test, y_test, metadata=metadata, y_train=y_train)
    print("[pipeline] DONE.")
    return metadata


if __name__ == "__main__":
    run_pipeline()
