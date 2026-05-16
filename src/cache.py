"""Generic caching helpers for reusable ML pipelines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_path_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def build_dataset_cache_fingerprint(*paths: Path) -> str:
    payload = [build_path_signature(Path(path)) for path in paths]
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def save_dataset_cache(
    cache_dir: Path,
    fingerprint: str,
    datasets: dict[str, pd.DataFrame],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in datasets.items():
        _to_parquet_safe(frame, cache_dir / f"{name}.parquet")
    (cache_dir / "fingerprint.txt").write_text(fingerprint)


def load_dataset_cache(
    cache_dir: Path,
    fingerprint: str,
    dataset_names: tuple[str, ...],
) -> dict[str, pd.DataFrame] | None:
    fingerprint_path = cache_dir / "fingerprint.txt"
    parquet_paths = [cache_dir / f"{name}.parquet" for name in dataset_names]

    if not fingerprint_path.exists() or not all(path.exists() for path in parquet_paths):
        return None
    if fingerprint_path.read_text().strip() != fingerprint:
        return None

    return {
        name: _from_parquet_safe(cache_dir / f"{name}.parquet")
        for name in dataset_names
    }


def save_experiment_result(
    cache_dir: Path,
    fingerprint: str,
    metadata: dict[str, Any],
    feature_importance: pd.DataFrame,
    test_predictions: pd.DataFrame,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    full_meta = {**metadata, "experiment_fingerprint": fingerprint}
    (cache_dir / "metadata.json").write_text(json.dumps(full_meta, indent=2))
    feature_importance.to_csv(cache_dir / "feature_importance.csv")
    test_predictions.to_csv(cache_dir / "test_predictions.csv", index=False)


def load_experiment_result(
    cache_dir: Path,
    fingerprint: str,
) -> dict[str, Any] | None:
    metadata_path = cache_dir / "metadata.json"
    feature_importance_path = cache_dir / "feature_importance.csv"
    prediction_path = cache_dir / "test_predictions.csv"

    try:
        metadata = json.loads(metadata_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None

    if metadata.get("experiment_fingerprint") != fingerprint:
        return None
    if not feature_importance_path.exists() or not prediction_path.exists():
        return None

    return {
        "metadata": metadata,
        "feature_importance": pd.read_csv(feature_importance_path, index_col=0),
        "test_predictions": pd.read_csv(prediction_path),
    }


def _detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    import datetime as dt

    tuple_columns: list[str] = []
    date_columns: list[str] = []

    if df.empty:
        return {"tuple_columns": tuple_columns, "date_columns": date_columns}

    for column in df.columns:
        sample = df[column].iloc[0]
        if isinstance(sample, (tuple, list)):
            tuple_columns.append(column)
        elif isinstance(sample, dt.date) and not isinstance(sample, dt.datetime):
            date_columns.append(column)

    return {"tuple_columns": tuple_columns, "date_columns": date_columns}


def _to_parquet_safe(df: pd.DataFrame, path: Path) -> None:
    column_types = _detect_column_types(df)
    sidecar_path = path.with_suffix(".columns.json")

    out = df.copy()
    for column in column_types["tuple_columns"]:
        out[column] = out[column].apply(list)

    out.to_parquet(path, engine="pyarrow")
    sidecar_path.write_text(json.dumps(column_types, indent=2))


def _from_parquet_safe(path: Path) -> pd.DataFrame:
    sidecar_path = path.with_suffix(".columns.json")
    df = pd.read_parquet(path, engine="pyarrow")

    if sidecar_path.exists():
        column_types = json.loads(sidecar_path.read_text())
        for column in column_types.get("tuple_columns", []):
            if column in df.columns:
                df[column] = df[column].apply(tuple)
        for column in column_types.get("date_columns", []):
            if column in df.columns:
                df[column] = pd.to_datetime(df[column]).dt.date

    return df
