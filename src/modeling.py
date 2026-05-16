"""Generic modeling helpers for the template pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_model(
    model_family: str = "base_model",
    random_seed: int = 42,
    **model_kwargs,
):
    if model_family != "base_model":
        raise ValueError(
            "Unsupported model_family. Keep the template generic by using "
            "model_family='base_model' or replacing make_base_model() for your project."
        )
    return make_base_model(random_seed=random_seed, **model_kwargs)


def make_base_model(
    random_seed: int = 42,
    **model_kwargs,
):
    del random_seed, model_kwargs
    raise NotImplementedError(
        "Implement make_base_model(...) with the estimator setup for your project."
    )


def predict_with_model(model, features: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(features), dtype=float)


def fit_model(
    model,
    train_features: pd.DataFrame,
    target: pd.Series,
    valid_features: pd.DataFrame | None = None,
    valid_target: pd.Series | None = None,
) -> None:
    del valid_features, valid_target
    model.fit(train_features, target)


def get_model_best_iteration(model) -> float:
    if hasattr(model, "n_estimators"):
        return float(model.n_estimators)
    return 0.0


def get_model_feature_importance(model, feature_columns: pd.Index) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importance_values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importance_values = np.abs(np.asarray(model.coef_, dtype=float))
    else:
        importance_values = np.zeros(len(feature_columns), dtype=float)

    return (
        pd.Series(importance_values, index=feature_columns)
        .sort_values(ascending=False)
        .to_frame(name="importance")
        .round(6)
    )


def transform_target(target: pd.Series, treatment: str) -> pd.Series:
    if treatment == "raw":
        return target.astype(float)
    if treatment == "log1p":
        return np.log1p(target.astype(float))
    raise ValueError(f"Unsupported target treatment: {treatment}")


def inverse_transform_target(values: np.ndarray, treatment: str) -> np.ndarray:
    if treatment == "raw":
        return values
    if treatment == "log1p":
        return np.expm1(values)
    raise ValueError(f"Unsupported target treatment: {treatment}")


def check_prediction_sanity(
    predictions: np.ndarray,
    truth: pd.Series,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    if np.isnan(predictions).any():
        rows.append({"check": "prediction_nan_detection", "status": "warn", "details": "predictions contain NaN"})
    else:
        rows.append({"check": "prediction_nan_detection", "status": "pass", "details": "no NaN predictions"})

    if np.isinf(predictions).any():
        rows.append({"check": "prediction_inf_detection", "status": "warn", "details": "predictions contain infinite values"})
    else:
        rows.append({"check": "prediction_inf_detection", "status": "pass", "details": "no infinite predictions"})

    if len(predictions) != len(truth):
        rows.append({"check": "prediction_length_alignment", "status": "fail", "details": "prediction and truth lengths differ"})
    else:
        rows.append({"check": "prediction_length_alignment", "status": "pass", "details": f"{len(predictions)} rows aligned"})

    return rows


def check_column_alignment(
    train_features: pd.DataFrame,
    valid_features: pd.DataFrame,
    test_features: pd.DataFrame | None = None,
) -> None:
    train_columns = list(train_features.columns)
    if train_columns != list(valid_features.columns):
        raise ValueError("Train and validation feature columns are not aligned.")
    if test_features is not None and train_columns != list(test_features.columns):
        raise ValueError("Train and test feature columns are not aligned.")


def check_no_null_or_inf(features: pd.DataFrame, dataset_name: str) -> None:
    if features.isna().any().any():
        raise ValueError(f"{dataset_name} contains null feature values.")
    numeric = features.select_dtypes(include=[np.number])
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError(f"{dataset_name} contains infinite feature values.")


def check_feature_correlation(
    features: pd.DataFrame,
    threshold: float = 0.95,
) -> list[tuple[str, str, float]]:
    if not 0 <= threshold <= 1:
        raise ValueError(f"Correlation threshold must be between 0 and 1, received {threshold}.")

    numeric_features = features.select_dtypes(include=[np.number])
    if numeric_features.shape[1] < 2:
        return []

    absolute_correlation = numeric_features.corr().abs()
    upper_triangle = np.triu(np.ones(absolute_correlation.shape, dtype=bool), k=1)
    correlated_pairs = absolute_correlation.where(upper_triangle).stack().sort_values(ascending=False)

    return [
        (left_column, right_column, float(correlation))
        for (left_column, right_column), correlation in correlated_pairs.items()
        if correlation >= threshold
    ]


def run_health_checks(
    train_features: pd.DataFrame,
    valid_features: pd.DataFrame,
    test_features: pd.DataFrame | None,
    train_sessions: pd.DataFrame,
    valid_sessions: pd.DataFrame,
    warnings: list[str],
    check_unique_index_fn,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    check_unique_index_fn(train_sessions, dataset_name="train_split")
    rows.append({"check": "index_uniqueness_train", "status": "pass", "details": "unique index"})
    check_unique_index_fn(valid_sessions, dataset_name="validation_split")
    rows.append({"check": "index_uniqueness_validation", "status": "pass", "details": "unique index"})

    check_column_alignment(train_features, valid_features, test_features)
    rows.append({"check": "column_alignment", "status": "pass", "details": f"{train_features.shape[1]} aligned features"})

    check_no_null_or_inf(train_features, dataset_name="train_features")
    check_no_null_or_inf(valid_features, dataset_name="valid_features")
    if test_features is not None:
        check_no_null_or_inf(test_features, dataset_name="test_features")
    rows.append({"check": "null_or_infinite_detection", "status": "pass", "details": "no null or infinite values"})

    constant_columns = [
        column for column in train_features.columns
        if train_features[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        rows.append({"check": "constant_column_detection", "status": "warn", "details": ", ".join(constant_columns)})
    else:
        rows.append({"check": "constant_column_detection", "status": "pass", "details": "no constant columns"})

    correlated_pairs = check_feature_correlation(train_features)
    if correlated_pairs:
        details = "; ".join(
            f"{left}~{right} ({correlation:.3f})"
            for left, right, correlation in correlated_pairs[:5]
        )
        rows.append({"check": "feature_correlation", "status": "warn", "details": details})
    else:
        rows.append({"check": "feature_correlation", "status": "pass", "details": "no highly correlated pairs"})

    for warning in warnings:
        rows.append({"check": "feature_warning", "status": "warn", "details": warning})

    return rows
