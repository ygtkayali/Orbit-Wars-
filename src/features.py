"""Reusable feature-family primitives for the template pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

FeatureBuilder = Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class FeatureFamily:
    name: str
    feature_names: tuple[str, ...]
    builder: FeatureBuilder

    def get_feature_names(self) -> tuple[str, ...]:
        return self.feature_names


def build_column_subset_features(
    train_sessions: pd.DataFrame,
    sessions: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    del train_sessions
    missing_columns = [column for column in columns if column not in sessions.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise KeyError(f"Requested baseline columns are missing from sessions: {missing}")
    return sessions.loc[:, list(columns)].copy()


def build_feature_family_registry(
    baseline_columns: tuple[str, ...] = (),
    extra_families: dict[str, FeatureFamily] | None = None,
) -> dict[str, FeatureFamily]:
    registry: dict[str, FeatureFamily] = {}
    if baseline_columns:
        registry["baseline"] = FeatureFamily(
            name="baseline",
            feature_names=baseline_columns,
            builder=lambda train_sessions, sessions: build_column_subset_features(
                train_sessions,
                sessions,
                baseline_columns,
            ),
        )
    if extra_families:
        registry.update(extra_families)
    return registry


def build_feature_matrices(
    train_split: pd.DataFrame,
    valid_split: pd.DataFrame,
    test_sessions: pd.DataFrame,
    family_registry: dict[str, FeatureFamily],
    feature_families: tuple[str, ...],
    selected_feature_names_by_family: dict[str, tuple[str, ...]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    warnings: list[str] = []
    train_frames: list[pd.DataFrame] = []
    valid_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []

    for family_name in feature_families:
        if family_name not in family_registry:
            raise KeyError(f"Unknown feature family: {family_name}")

        family = family_registry[family_name]
        train_frame = family.builder(train_split, train_split)
        valid_frame = family.builder(train_split, valid_split)
        test_frame = family.builder(train_split, test_sessions)

        selected_feature_names = None
        if selected_feature_names_by_family:
            selected_feature_names = selected_feature_names_by_family.get(family_name)

        if selected_feature_names is not None:
            train_frame = _select_feature_columns(train_frame, selected_feature_names, family_name)
            valid_frame = _select_feature_columns(valid_frame, selected_feature_names, family_name)
            test_frame = _select_feature_columns(test_frame, selected_feature_names, family_name)
        elif family.feature_names:
            train_frame = _select_feature_columns(train_frame, family.feature_names, family_name)
            valid_frame = _select_feature_columns(valid_frame, family.feature_names, family_name)
            test_frame = _select_feature_columns(test_frame, family.feature_names, family_name)

        empty_columns = [column for column in train_frame.columns if train_frame[column].isna().all()]
        if empty_columns:
            warnings.append(
                f"{family_name} contains all-null columns: {', '.join(empty_columns)}"
            )

        train_frames.append(train_frame)
        valid_frames.append(valid_frame)
        test_frames.append(test_frame)

    train_features = _combine_feature_frames(train_frames, train_split.index)
    valid_features = _combine_feature_frames(valid_frames, valid_split.index)
    test_features = _combine_feature_frames(test_frames, test_sessions.index)

    return train_features, valid_features, test_features, warnings


def _select_feature_columns(
    frame: pd.DataFrame,
    selected_feature_names: tuple[str, ...],
    family_name: str,
) -> pd.DataFrame:
    missing_columns = [column for column in selected_feature_names if column not in frame.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise KeyError(f"{family_name} did not produce expected columns: {missing}")
    return frame.loc[:, list(selected_feature_names)].copy()


def _combine_feature_frames(
    frames: list[pd.DataFrame],
    index: pd.Index,
) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(index=index)

    combined = pd.concat(frames, axis=1)
    if combined.columns.duplicated().any():
        duplicates = combined.columns[combined.columns.duplicated()].tolist()
        duplicate_names = ", ".join(sorted(set(duplicates)))
        raise ValueError(f"Duplicate feature column names detected: {duplicate_names}")
    return combined
