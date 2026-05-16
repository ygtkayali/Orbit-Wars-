from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    feature_families: tuple[str, ...]
    target_treatment: str = "raw"
    model_family: str = "base_model"


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    run_date_utc: str
    result_source: str
    metrics: dict[str, float]
    feature_columns: list[str]
    warnings: list[str] = field(default_factory=list)
    health_check_rows: list[dict[str, Any]] = field(default_factory=list)
    split_labels: list[str] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    test_prediction_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
