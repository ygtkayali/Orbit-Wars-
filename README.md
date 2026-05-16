# DS Project Template

A reusable data science project template with a modular ML pipeline.

## Project Structure

```
.
├── data/
│   ├── raw/              # Raw data files (train.csv, test.csv)
│   └── processed/        # Cached/processed data
├── notebooks/
│   ├── eda.ipynb                          # Exploratory data analysis
│   ├── baseline_model.ipynb               # Minimal baseline model
│   ├── feature_hypothesis_exploration.ipynb  # Feature hypothesis testing
│   ├── feature_iteration.ipynb            # Feature ablation experiments
│   └── full_pipeline.ipynb                # Full experiment runs + submission
└── src/
    ├── __init__.py
    ├── data_types.py  # ExperimentConfig, ExperimentResult
    ├── cache.py       # Parquet + experiment result caching
    ├── data.py        # Generic loading, table-builder hook, splitting
    ├── features.py    # Feature families + matrix assembly
    ├── modeling.py    # Replaceable base-model hook + health checks
    └── pipeline.py    # MLPipeline orchestrator
```

## Quick Start

1. **Implement your table builder** in `src/data.py`:
   - replace `build_modeling_table()` with your project aggregation logic
   - keep the returned table indexed by your row or entity ID
   - include the target column only when `include_target=True`
2. **Define your baseline feature family**:
   - pass baseline columns into `build_feature_family_registry(...)`, or
   - register custom `FeatureFamily` builders in `src/features.py`
3. **Configure the pipeline in notebooks**:
   - import from `src`
   - pass `table_builder=build_modeling_table`
   - set `target_column` and `group_column` for your dataset
4. **Adjust modeling** in `src/modeling.py`:
   - implement `make_base_model(...)` with your own estimator setup
   - keep `model_family='base_model'` unless you explicitly expand the template
5. **Place data** in `data/raw/`
6. **Run `eda.ipynb`** → `baseline_model.ipynb` → `feature_iteration.ipynb` → `full_pipeline.ipynb`

## Key Concepts

### Feature Families
Features are grouped into **families** — named collections with a builder function.
Each builder follows the signature: `(train_sessions, sessions) -> DataFrame`.

### Experiment Pipeline
The `MLPipeline` class handles:
- Cached canonical dataset materialization (parquet with fingerprinting)
- Generic split orchestration with grouped stratified K-fold by default
- Feature matrix assembly from family registry
- Model training through one replaceable base-model hook
- Health checks (alignment, nulls, correlation, duplicate index, warnings)
- Experiment result caching
- Test predictions and submission export

### Ablation Workflow
1. Register a new feature family
2. Run `pipeline.run_feature_family_ablation("family_name")` — tests each feature individually
3. Keep features that improve RMSE, drop the rest
4. Run `pipeline.run_feature_family_bundle_experiment(...)` to validate the kept bundle
