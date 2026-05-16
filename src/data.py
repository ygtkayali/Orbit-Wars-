"""Project-agnostic data loading and split helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

RawDataLoader = Callable[[Path, Path], tuple[pd.DataFrame, pd.DataFrame]]
TableBuilder = Callable[[pd.DataFrame, bool], pd.DataFrame]
StratificationBuilder = Callable[[pd.DataFrame, str], pd.Series]


def read_table(path: Path, **read_kwargs) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, **read_kwargs)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path, **read_kwargs)
    raise ValueError(f"Unsupported data file type: {path.suffix}")


def load_raw_data(
    train_path: Path,
    test_path: Path,
    loader: RawDataLoader | None = None,
    **read_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if loader is not None:
        return loader(train_path, test_path)
    return read_table(train_path, **read_kwargs), read_table(test_path, **read_kwargs)


def build_modeling_table(df: pd.DataFrame, include_target: bool) -> pd.DataFrame:
    del df, include_target
    raise NotImplementedError(
        "Implement build_modeling_table(df, include_target) for your project schema."
    )


def build_canonical_datasets(
    train_path: Path,
    test_path: Path,
    table_builder: TableBuilder = build_modeling_table,
    raw_loader: RawDataLoader | None = None,
    **read_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = load_raw_data(
        train_path=train_path,
        test_path=test_path,
        loader=raw_loader,
        **read_kwargs,
    )
    train_sessions = table_builder(train_df, include_target=True)
    test_sessions = table_builder(test_df, include_target=False)
    check_unique_index(train_sessions, dataset_name="train_sessions")
    check_unique_index(test_sessions, dataset_name="test_sessions")
    return train_sessions, test_sessions


def make_stratified_group_kfold_split(
    train_sessions: pd.DataFrame,
    target_column: str,
    group_column: str | None = None,
    stratification_target_builder: StratificationBuilder | None = None,
    n_splits: int = 5,
    fold_index: int = 0,
    random_seed: int = 42,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if target_column not in train_sessions.columns:
        raise KeyError(f"train_sessions must include target column: {target_column}")

    split_labels = [f"stratified_group_kfold_{n_splits}_fold_{fold_index}"]
    stratification_target = (
        stratification_target_builder(train_sessions, target_column)
        if stratification_target_builder is not None
        else train_sessions[target_column].astype(float)
    )
    stratified_bins = pd.qcut(
        stratification_target,
        q=min(n_bins, max(2, train_sessions.shape[0])),
        labels=False,
        duplicates="drop",
    )

    if group_column is None:
        return _make_stratified_kfold_split(
            train_sessions=train_sessions,
            stratified_bins=stratified_bins,
            n_splits=n_splits,
            fold_index=fold_index,
            random_seed=random_seed,
            split_labels=split_labels,
        )

    if group_column not in train_sessions.columns:
        raise KeyError(f"train_sessions must include group column: {group_column}")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    splits = list(
        splitter.split(
            train_sessions,
            y=stratified_bins,
            groups=train_sessions[group_column],
        )
    )
    return _materialize_split(
        train_sessions=train_sessions,
        splits=splits,
        fold_index=fold_index,
        split_labels=split_labels,
        group_column=group_column,
    )


def _make_stratified_kfold_split(
    train_sessions: pd.DataFrame,
    stratified_bins: pd.Series,
    n_splits: int,
    fold_index: int,
    random_seed: int,
    split_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    del stratified_bins
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    splits = list(splitter.split(train_sessions))
    split_labels[0] = f"kfold_{n_splits}_fold_{fold_index}"
    return _materialize_split(
        train_sessions=train_sessions,
        splits=splits,
        fold_index=fold_index,
        split_labels=split_labels,
        group_column=None,
    )


def _materialize_split(
    train_sessions: pd.DataFrame,
    splits: list[tuple[pd.Index, pd.Index]],
    fold_index: int,
    split_labels: list[str],
    group_column: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if fold_index < 0 or fold_index >= len(splits):
        raise ValueError(f"fold_index must be in [0, {len(splits) - 1}], received {fold_index}.")

    train_positions, valid_positions = splits[fold_index]
    train_split = train_sessions.iloc[train_positions].copy()
    valid_split = train_sessions.iloc[valid_positions].copy()

    if set(train_split.index) & set(valid_split.index):
        raise ValueError("Train and validation splits share index values.")
    if group_column is not None:
        train_groups = set(train_split[group_column])
        valid_groups = set(valid_split[group_column])
        if train_groups & valid_groups:
            raise ValueError("Train and validation splits share group IDs.")

    return train_split, valid_split, split_labels


def check_unique_index(df: pd.DataFrame, dataset_name: str) -> None:
    if not df.index.is_unique:
        raise ValueError(f"{dataset_name} contains duplicate index values.")
