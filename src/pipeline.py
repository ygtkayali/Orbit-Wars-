from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .cache import (
    build_dataset_cache_fingerprint,
    build_path_signature,
    load_dataset_cache,
    load_experiment_result,
    save_dataset_cache,
    save_experiment_result,
)
from .data import (
    build_canonical_datasets,
    build_modeling_table,
    check_unique_index,
    load_raw_data,
    make_stratified_group_kfold_split,
)
from .data_types import ExperimentConfig, ExperimentResult
from .features import FeatureFamily, build_feature_family_registry, build_feature_matrices
from .modeling import (
    check_prediction_sanity,
    fit_model,
    get_model_best_iteration,
    get_model_feature_importance,
    inverse_transform_target,
    make_model,
    predict_with_model,
    run_health_checks,
    transform_target,
)


class MLPipeline:
    def __init__(
        self,
        train_path: Path,
        test_path: Path,
        artifacts_dir: Path,
        table_builder: Callable[[pd.DataFrame, bool], pd.DataFrame] = build_modeling_table,
        family_registry: dict[str, FeatureFamily] | None = None,
        baseline_columns: tuple[str, ...] = (),
        target_column: str = "target",
        group_column: str | None = None,
        raw_loader: Callable[[Path, Path], tuple[pd.DataFrame, pd.DataFrame]] | None = None,
        split_builder: Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, list[str]]] | None = None,
        stratification_target_builder: Callable[[pd.DataFrame, str], pd.Series] | None = None,
        random_seed: int = 42,
        cv_n_splits: int = 5,
        cv_fold_index: int = 0,
        cv_random_seed: int = 42,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.table_builder = table_builder
        self.target_column = target_column
        self.group_column = group_column
        self.raw_loader = raw_loader
        self.split_builder = split_builder
        self.stratification_target_builder = stratification_target_builder
        self.random_seed = random_seed
        self.cv_n_splits = cv_n_splits
        self.cv_fold_index = cv_fold_index
        self.cv_random_seed = cv_random_seed
        self.model_kwargs = model_kwargs or {}
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.family_registry = family_registry or build_feature_family_registry(
            baseline_columns=baseline_columns,
        )
        self._cached_context: tuple[
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            list[str],
        ] | None = None

    def load_raw_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return load_raw_data(
            train_path=self.train_path,
            test_path=self.test_path,
            loader=self.raw_loader,
        )

    def build_modeling_table(self, df: pd.DataFrame, include_target: bool) -> pd.DataFrame:
        return self.table_builder(df, include_target)

    def build_canonical_datasets(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        cache_dir = self.artifacts_dir / "dataset_cache"
        fingerprint = build_dataset_cache_fingerprint(self.train_path, self.test_path)
        cached = load_dataset_cache(
            cache_dir=cache_dir,
            fingerprint=fingerprint,
            dataset_names=("train_sessions", "test_sessions"),
        )
        if cached is not None:
            return cached["train_sessions"], cached["test_sessions"]

        train_sessions, test_sessions = build_canonical_datasets(
            train_path=self.train_path,
            test_path=self.test_path,
            table_builder=self.table_builder,
            raw_loader=self.raw_loader,
        )
        save_dataset_cache(
            cache_dir=cache_dir,
            fingerprint=fingerprint,
            datasets={
                "train_sessions": train_sessions,
                "test_sessions": test_sessions,
            },
        )
        return train_sessions, test_sessions

    def make_validation_split(
        self,
        train_sessions: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        if self.split_builder is not None:
            return self.split_builder(train_sessions)
        return make_stratified_group_kfold_split(
            train_sessions=train_sessions,
            target_column=self.target_column,
            group_column=self.group_column,
            stratification_target_builder=self.stratification_target_builder,
            n_splits=self.cv_n_splits,
            fold_index=self.cv_fold_index,
            random_seed=self.cv_random_seed,
        )

    def run_experiments(
        self,
        configs: list[ExperimentConfig],
        force_rerun_experiments: set[str] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, ExperimentResult]]:
        train_sessions, test_sessions, train_split, valid_split, split_labels = (
            self._prepare_experiment_context()
        )
        force_rerun_experiments = force_rerun_experiments or set()

        results: dict[str, ExperimentResult] = {}
        summary_rows: list[dict[str, Any]] = []
        baseline_rmse: float | None = None

        for config in configs:
            experiment_fingerprint = self._build_experiment_fingerprint(config)
            if config.name in force_rerun_experiments:
                result = None
            else:
                result = self._load_cached_experiment_result(config, experiment_fingerprint)

            if result is None:
                result = self.run_single_experiment(
                    config=config,
                    train_split=train_split,
                    valid_split=valid_split,
                    test_sessions=test_sessions,
                    full_train=train_sessions,
                    split_labels=split_labels,
                )
                self._save_experiment_result(result, experiment_fingerprint)

            results[config.name] = result
            if config.name == "baseline":
                baseline_rmse = result.metrics["rmse"]

        for config in configs:
            result = results[config.name]
            summary_rows.append(
                {
                    "run_date_utc": result.run_date_utc,
                    "result_source": result.result_source,
                    "experiment_name": config.name,
                    "split_definition": " | ".join(result.split_labels),
                    "target_treatment": config.target_treatment,
                    "model_family": config.model_family,
                    "feature_families": ", ".join(config.feature_families),
                    "feature_count": len(result.feature_columns),
                    "validation_rmse": result.metrics["rmse"],
                    "validation_mae": result.metrics["mae"],
                    "validation_r2": result.metrics["r2"],
                    "delta_vs_baseline_rmse": (
                        result.metrics["rmse"] - baseline_rmse
                        if baseline_rmse is not None
                        else 0.0
                    ),
                    "validation_warning_count": len(result.warnings),
                    "validation_warnings": " | ".join(result.warnings) if result.warnings else "",
                    "best_iteration": result.metrics["best_iteration"],
                }
            )

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(self.artifacts_dir / "experiment_summary.csv", index=False)
        return summary_df, results

    def run_feature_family_ablation(
        self,
        family_name: str,
        baseline_feature_families: tuple[str, ...] = ("baseline",),
    ) -> tuple[pd.DataFrame, dict[str, ExperimentResult]]:
        if family_name not in self.family_registry:
            raise KeyError(f"Unknown feature family: {family_name}")

        family = self.family_registry[family_name]
        configs = [
            ExperimentConfig(name="baseline", feature_families=baseline_feature_families),
        ]
        for feature_name in family.get_feature_names():
            configs.append(
                ExperimentConfig(
                    name=f"{family_name}__{feature_name}",
                    feature_families=baseline_feature_families + (family_name,),
                )
            )

        train_sessions, test_sessions, train_split, valid_split, split_labels = (
            self._prepare_experiment_context()
        )
        results: dict[str, ExperimentResult] = {}
        summary_rows: list[dict[str, Any]] = []
        baseline_rmse: float | None = None

        for config in configs:
            selected_features = None
            if config.name != "baseline":
                selected_features = {family_name: (config.name.split("__", 1)[1],)}
            result = self.run_single_experiment(
                config=config,
                train_split=train_split,
                valid_split=valid_split,
                test_sessions=test_sessions,
                full_train=train_sessions,
                split_labels=split_labels,
                selected_feature_names_by_family=selected_features,
            )
            results[config.name] = result
            if config.name == "baseline":
                baseline_rmse = result.metrics["rmse"]

        for name, result in results.items():
            summary_rows.append(
                {
                    "experiment_name": name,
                    "validation_rmse": result.metrics["rmse"],
                    "delta_vs_baseline_rmse": (
                        result.metrics["rmse"] - baseline_rmse
                        if baseline_rmse is not None
                        else 0.0
                    ),
                    "feature_count": len(result.feature_columns),
                    "warnings": " | ".join(result.warnings) if result.warnings else "",
                }
            )

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(self.artifacts_dir / "ablation_summary.csv", index=False)
        return summary_df, results

    def run_feature_family_bundle_experiment(
        self,
        family_name: str,
        selected_feature_names: tuple[str, ...],
        baseline_feature_families: tuple[str, ...] = ("baseline",),
    ) -> ExperimentResult:
        train_sessions, test_sessions, train_split, valid_split, split_labels = (
            self._prepare_experiment_context()
        )
        config = ExperimentConfig(
            name=f"{family_name}_bundle",
            feature_families=baseline_feature_families + (family_name,),
        )
        return self.run_single_experiment(
            config=config,
            train_split=train_split,
            valid_split=valid_split,
            test_sessions=test_sessions,
            full_train=train_sessions,
            split_labels=split_labels,
            selected_feature_names_by_family={family_name: selected_feature_names},
        )

    def run_single_experiment(
        self,
        config: ExperimentConfig,
        train_split: pd.DataFrame,
        valid_split: pd.DataFrame,
        test_sessions: pd.DataFrame,
        full_train: pd.DataFrame,
        split_labels: list[str],
        selected_feature_names_by_family: dict[str, tuple[str, ...]] | None = None,
    ) -> ExperimentResult:
        train_features, valid_features, test_features, warnings = build_feature_matrices(
            train_split=train_split,
            valid_split=valid_split,
            test_sessions=test_sessions,
            family_registry=self.family_registry,
            feature_families=config.feature_families,
            selected_feature_names_by_family=selected_feature_names_by_family,
        )

        health_check_rows = run_health_checks(
            train_features=train_features,
            valid_features=valid_features,
            test_features=test_features,
            train_sessions=train_split,
            valid_sessions=valid_split,
            warnings=warnings,
            check_unique_index_fn=check_unique_index,
        )

        y_train = transform_target(train_split[self.target_column], config.target_treatment)
        y_valid = transform_target(valid_split[self.target_column], config.target_treatment)
        model = make_model(
            model_family=config.model_family,
            random_seed=self.random_seed,
            **self.model_kwargs,
        )
        fit_model(model, train_features, y_train, valid_features, y_valid)

        validation_pred = predict_with_model(model, valid_features)
        validation_pred = inverse_transform_target(validation_pred, config.target_treatment)
        validation_truth = valid_split[self.target_column].astype(float)
        health_check_rows.extend(check_prediction_sanity(validation_pred, validation_truth))

        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(validation_truth, validation_pred))),
            "mae": float(mean_absolute_error(validation_truth, validation_pred)),
            "r2": float(r2_score(validation_truth, validation_pred)),
            "best_iteration": get_model_best_iteration(model),
        }
        feature_importance = get_model_feature_importance(model, train_features.columns)

        final_train_features, _, final_test_features, _ = build_feature_matrices(
            train_split=full_train,
            valid_split=valid_split,
            test_sessions=test_sessions,
            family_registry=self.family_registry,
            feature_families=config.feature_families,
            selected_feature_names_by_family=selected_feature_names_by_family,
        )
        final_target = transform_target(full_train[self.target_column], config.target_treatment)
        final_model = make_model(
            model_family=config.model_family,
            random_seed=self.random_seed,
            **self.model_kwargs,
        )
        fit_model(final_model, final_train_features, final_target)
        test_predictions = predict_with_model(final_model, final_test_features)
        test_predictions = inverse_transform_target(test_predictions, config.target_treatment)
        test_prediction_frame = pd.DataFrame(
            {
                "row_id": final_test_features.index,
                "prediction": test_predictions,
            }
        )

        return ExperimentResult(
            config=config,
            run_date_utc=datetime.now(timezone.utc).isoformat(),
            result_source="fresh",
            metrics=metrics,
            feature_columns=list(train_features.columns),
            warnings=warnings,
            health_check_rows=health_check_rows,
            split_labels=split_labels,
            split_counts={"train": int(train_split.shape[0]), "validation": int(valid_split.shape[0])},
            feature_importance=feature_importance,
            test_prediction_frame=test_prediction_frame,
        )

    def _prepare_experiment_context(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
        if self._cached_context is not None:
            return self._cached_context

        train_sessions, test_sessions = self.build_canonical_datasets()
        train_split, valid_split, split_labels = self.make_validation_split(train_sessions)
        self._cached_context = (
            train_sessions,
            test_sessions,
            train_split,
            valid_split,
            split_labels,
        )
        return self._cached_context

    def _build_experiment_fingerprint(self, config: ExperimentConfig) -> str:
        payload = {
            "config": {
                "name": config.name,
                "feature_families": config.feature_families,
                "target_treatment": config.target_treatment,
                "model_family": config.model_family,
            },
            "train_path": build_path_signature(self.train_path),
            "test_path": build_path_signature(self.test_path),
            "pipeline_source": inspect.getsource(self.__class__),
            "table_builder_source": inspect.getsource(self.table_builder),
            "family_registry_source": {
                name: inspect.getsource(family.builder)
                for name, family in self.family_registry.items()
            },
            "target_column": self.target_column,
            "group_column": self.group_column,
            "model_kwargs": self.model_kwargs,
        }
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _load_cached_experiment_result(
        self,
        config: ExperimentConfig,
        experiment_fingerprint: str,
    ) -> ExperimentResult | None:
        cached = load_experiment_result(
            cache_dir=self.artifacts_dir / "experiment_cache" / config.name,
            fingerprint=experiment_fingerprint,
        )
        if cached is None:
            return None

        metadata = cached["metadata"]
        return ExperimentResult(
            config=config,
            run_date_utc=metadata["run_date_utc"],
            result_source="cache",
            metrics=metadata["metrics"],
            feature_columns=metadata["feature_columns"],
            warnings=metadata.get("warnings", []),
            health_check_rows=metadata.get("health_check_rows", []),
            split_labels=metadata.get("split_labels", []),
            split_counts=metadata.get("split_counts", {}),
            feature_importance=cached["feature_importance"],
            test_prediction_frame=cached["test_predictions"],
        )

    def _save_experiment_result(
        self,
        result: ExperimentResult,
        experiment_fingerprint: str,
    ) -> None:
        metadata = {
            "run_date_utc": result.run_date_utc,
            "metrics": result.metrics,
            "feature_columns": result.feature_columns,
            "warnings": result.warnings,
            "health_check_rows": result.health_check_rows,
            "split_labels": result.split_labels,
            "split_counts": result.split_counts,
        }
        save_experiment_result(
            cache_dir=self.artifacts_dir / "experiment_cache" / result.config.name,
            fingerprint=experiment_fingerprint,
            metadata=metadata,
            feature_importance=result.feature_importance,
            test_predictions=result.test_prediction_frame,
        )
