#!/usr/bin/env python3
"""Train a surrogate model from tuning JSONL data and propose overrides.

This does not replace validation in the Orbit Wars harness. It ranks candidates
to spend fewer expensive harness runs on weak constant combinations.

Example: python3 tools/train_tuning_surrogate.py --input tools/tuning_data/capture_buffering.jsonl --batch capture_buffering --model auto --proposals 2000 --top-k 20 --output-dir tools/tuning_proposals/capture_buffering_latest --evaluate-top --evaluate-split validation --evaluate-workers 4
"""

import argparse
import json
import math
import os
import random
import statistics
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from main_agent import constants
from tools import tune_constants

MODEL_VERSION = 1


def _load_rows(paths):
    rows = []
    for path in paths:
        path = Path(path)
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def _feature_names(rows, batch_names):
    names = []
    for batch_name in batch_names:
        names.extend(constants.TUNING_BATCHES[batch_name])
    for row in rows:
        for name in row.get("overrides", {}):
            if name not in names:
                names.append(name)
    return tuple(dict.fromkeys(names))


def _base_value(name):
    return getattr(constants, name)


def _features_for_overrides(feature_names, overrides):
    return [float(overrides.get(name, _base_value(name))) for name in feature_names]


def _value(value, default=0.0):
    return default if value is None else float(value)


def _game_score(row):
    result = row["result"]
    if result.get("error"):
        return -500.0

    score = (
        1000.0 * _value(result.get("win"))
        - 1000.0 * _value(result.get("loss"))
        + 0.02 * _value(result.get("accumulated"))
        + 0.2 * _value(result.get("ship_delta"))
        - 35.0 * float(bool(result.get("stalled")))
        - 10.0 * float(bool(result.get("truncated")))
    )

    snapshots = row.get("snapshots", {})
    snap100 = snapshots.get("100", {})
    snap350 = snapshots.get("350", {})
    score += 2.0 * _value(snap100.get("prod_delta"))
    score += 1.0 * _value(snap350.get("prod_delta"))
    return score


def _aggregate_candidates(rows, feature_names):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["candidate_id"]].append(row)

    records = []
    for candidate_id, items in grouped.items():
        overrides = items[0].get("overrides", {})
        scores = [_game_score(row) for row in items]
        wins = sum(row["result"].get("win", 0) for row in items)
        losses = sum(row["result"].get("loss", 0) for row in items)
        draws = sum(row["result"].get("draw", 0) for row in items)
        errors = sum(1 for row in items if row["result"].get("error"))
        stalls = sum(1 for row in items if row["result"].get("stalled"))
        truncated = sum(1 for row in items if row["result"].get("truncated"))
        clean = max(1, wins + losses + draws)
        side_wins = defaultdict(int)
        for row in items:
            side_wins[row["side"]] += row["result"].get("win", 0)
        side_gap = abs(side_wins.get("new=P0", 0) - side_wins.get("new=P1", 0))
        objective = statistics.fmean(scores) - 10.0 * side_gap
        records.append({
            "candidate_id": candidate_id,
            "overrides": overrides,
            "features": _features_for_overrides(feature_names, overrides),
            "objective": objective,
            "games": len(items),
            "win_rate": wins / clean,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "errors": errors,
            "stalls": stalls,
            "truncated": truncated,
            "side_gap": side_gap,
        })
    return records


def _train_test_split(records, random_seed, test_frac=0.2):
    shuffled = list(records)
    random.Random(random_seed).shuffle(shuffled)
    if len(shuffled) < 5:
        return shuffled, []
    test_size = max(1, int(round(len(shuffled) * test_frac)))
    return shuffled[test_size:], shuffled[:test_size]


def _mae(values):
    values = list(values)
    return sum(abs(pred - actual) for pred, actual in values) / len(values) if values else None


def _rank_corr(pairs):
    if len(pairs) < 2:
        return None
    pred_order = {idx: rank for rank, (idx, _pred, _actual) in enumerate(
        sorted(pairs, key=lambda item: item[1])
    )}
    actual_order = {idx: rank for rank, (idx, _pred, _actual) in enumerate(
        sorted(pairs, key=lambda item: item[2])
    )}
    n = len(pairs)
    diff_sq = sum((pred_order[idx] - actual_order[idx]) ** 2 for idx, _pred, _actual in pairs)
    return 1.0 - (6.0 * diff_sq) / (n * (n * n - 1))


def _import_model(model_name, random_seed):
    if model_name in ("auto", "lightgbm"):
        try:
            from lightgbm import LGBMRegressor
            return "lightgbm", LGBMRegressor(
                n_estimators=160,
                learning_rate=0.045,
                num_leaves=15,
                min_child_samples=3,
                subsample=0.85,
                colsample_bytree=0.9,
                random_state=random_seed,
                verbosity=-1,
            )
        except ImportError:
            if model_name == "lightgbm":
                raise

    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    if model_name == "random_forest":
        return "random_forest", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=random_seed,
            n_jobs=-1,
        )
    return "extra_trees", ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=random_seed,
        n_jobs=-1,
    )


def _fit_model(records, model_name, random_seed):
    actual_name, model = _import_model(model_name, random_seed)
    x_train = [record["features"] for record in records]
    y_train = [record["objective"] for record in records]
    model.fit(x_train, y_train)
    return actual_name, model


def _predict_with_uncertainty(model, features):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pred = float(model.predict([features])[0])
    estimators = getattr(model, "estimators_", None)
    if estimators is None:
        return pred, None
    tree_preds = []
    for estimator in estimators:
        try:
            tree_preds.append(float(estimator.predict([features])[0]))
        except AttributeError:
            continue
    if len(tree_preds) < 2:
        return pred, None
    return pred, statistics.pstdev(tree_preds)


def _evaluate_model(model, records):
    pairs = []
    for idx, record in enumerate(records):
        pred, _uncertainty = _predict_with_uncertainty(model, record["features"])
        pairs.append((idx, pred, record["objective"]))
    return {
        "mae": _mae((pred, actual) for _idx, pred, actual in pairs),
        "rank_corr": _rank_corr(pairs),
        "records": len(records),
    }


def _sample_candidate(batch_names, rng):
    return tune_constants.sample_overrides(batch_names, rng)


def _proposal_candidates(args, existing_records):
    rng = random.Random(args.random_seed + 1)
    seen = {json.dumps(record["overrides"], sort_keys=True) for record in existing_records}
    proposals = []
    while len(proposals) < args.proposals:
        overrides = _sample_candidate(args.batch, rng)
        key = json.dumps(overrides, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        proposals.append(overrides)
    return proposals


def _rank_proposals(model, feature_names, proposals, risk_weight):
    ranked = []
    for overrides in proposals:
        features = _features_for_overrides(feature_names, overrides)
        pred, uncertainty = _predict_with_uncertainty(model, features)
        penalty = risk_weight * uncertainty if uncertainty is not None else 0.0
        ranked.append({
            "predicted_objective": pred,
            "uncertainty": uncertainty,
            "risk_adjusted_score": pred - penalty,
            "overrides": overrides,
        })
    ranked.sort(key=lambda item: item["risk_adjusted_score"], reverse=True)
    return ranked


def _output_dir(args):
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _write_outputs(args, payload):
    output_dir = _output_dir(args)
    summary_path = output_dir / "summary.json"
    _write_json(summary_path, payload)

    for idx, proposal in enumerate(payload["top_proposals"], 1):
        path = output_dir / f"proposal_{idx:03d}.json"
        _write_json(path, {"overrides": proposal["overrides"]})
    return summary_path


def _evaluate_top_proposal(args, top_proposal):
    print(
        f"evaluating top proposal on split={args.evaluate_split} "
        f"baseline={args.evaluate_baseline}"
    )
    metrics = tune_constants.evaluate_overrides(
        top_proposal["overrides"],
        tune_constants.SEED_SPLITS[args.evaluate_split],
        args.evaluate_baseline,
        workers=args.evaluate_workers,
        turns=args.evaluate_turns,
    )
    payload = {
        "method": "surrogate_top_evaluate",
        "split": args.evaluate_split,
        "baseline": args.evaluate_baseline,
        "turns": args.evaluate_turns,
        "proposal_rank": 1,
        "proposal": top_proposal,
        "metrics": metrics,
    }
    if args.evaluate_output:
        output_path = Path(args.evaluate_output)
        if not output_path.is_absolute():
            output_path = REPO_ROOT / output_path
    else:
        output_path = _output_dir(args) / f"evaluation_top_001_{args.evaluate_split}.json"
    _write_json(output_path, payload)
    return output_path, payload


def train_and_propose(args):
    rows = _load_rows(args.input)
    if not rows:
        raise SystemExit("No dataset rows found.")

    feature_names = _feature_names(rows, args.batch)
    records = _aggregate_candidates(rows, feature_names)
    if len(records) < 3:
        raise SystemExit("Need at least 3 unique candidates to train a useful surrogate.")

    train_records, test_records = _train_test_split(records, args.random_seed)
    actual_model, model = _fit_model(train_records, args.model, args.random_seed)
    train_eval = _evaluate_model(model, train_records)
    test_eval = _evaluate_model(model, test_records) if test_records else None

    model = _fit_model(records, args.model, args.random_seed)[1]
    proposals = _proposal_candidates(args, records)
    ranked = _rank_proposals(model, feature_names, proposals, args.risk_weight)
    top = ranked[:args.top_k]

    run_id = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    payload = {
        "run_id": run_id,
        "model_version": MODEL_VERSION,
        "model": actual_model,
        "inputs": [str(path) for path in args.input],
        "batches": list(args.batch),
        "feature_names": list(feature_names),
        "candidate_records": len(records),
        "dataset_rows": len(rows),
        "train_eval": train_eval,
        "test_eval": test_eval,
        "proposal_count": len(proposals),
        "risk_weight": args.risk_weight,
        "top_proposals": top,
        "observed_best": sorted(
            ({
                "candidate_id": record["candidate_id"],
                "objective": record["objective"],
                "win_rate": record["win_rate"],
                "games": record["games"],
                "overrides": record["overrides"],
            }
             for record in records),
            key=lambda item: item["objective"],
            reverse=True,
        )[:args.top_k],
    }

    if args.evaluate_top:
        evaluation_path, evaluation_payload = _evaluate_top_proposal(args, top[0])
        payload["top_evaluation"] = {
            "path": str(evaluation_path),
            "split": args.evaluate_split,
            "baseline": args.evaluate_baseline,
            "turns": args.evaluate_turns,
            "metrics": evaluation_payload["metrics"],
        }

    summary_path = _write_outputs(args, payload)

    print(f"model={actual_model} candidates={len(records)} rows={len(rows)}")
    print(f"train_mae={_fmt_metric(train_eval['mae'])} train_rank_corr={_fmt_metric(train_eval['rank_corr'])}")
    if test_eval:
        print(f"test_mae={_fmt_metric(test_eval['mae'])} test_rank_corr={_fmt_metric(test_eval['rank_corr'])}")
    print(f"wrote {summary_path}")
    if args.evaluate_top:
        print(f"wrote {payload['top_evaluation']['path']}")
    print("top proposals:")
    for idx, proposal in enumerate(top[: min(5, len(top))], 1):
        uncertainty = proposal["uncertainty"]
        unc_text = "n/a" if uncertainty is None else f"{uncertainty:.3f}"
        print(
            f"  {idx:02d}. score={proposal['risk_adjusted_score']:.3f} "
            f"pred={proposal['predicted_objective']:.3f} uncertainty={unc_text}"
        )


def _fmt_metric(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.4f}"


def main():
    parser = argparse.ArgumentParser(description="Train a tuning surrogate and propose constant overrides")
    parser.add_argument("--input", action="append", required=True, help="Tuning JSONL file; repeatable")
    parser.add_argument("--batch", action="append", choices=sorted(constants.TUNING_BATCHES), required=True)
    parser.add_argument("--model", choices=("auto", "lightgbm", "extra_trees", "random_forest"), default="auto")
    parser.add_argument("--proposals", type=int, default=1000, help="Random candidates to rank")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--risk-weight", type=float, default=0.25)
    parser.add_argument("--random-seed", type=int, default=1729)
    parser.add_argument("--output-dir", default="tools/tuning_proposals/latest")
    parser.add_argument("--evaluate-top", action="store_true", help="Evaluate proposal_001 after training")
    parser.add_argument("--evaluate-split", choices=sorted(tune_constants.SEED_SPLITS), default="validation")
    parser.add_argument("--evaluate-baseline", default=tune_constants.DEFAULT_BASELINE)
    parser.add_argument("--evaluate-workers", type=int, default=None)
    parser.add_argument("--evaluate-turns", type=int, default=None)
    parser.add_argument("--evaluate-output", help="Evaluation JSON path; defaults inside --output-dir")
    args = parser.parse_args()

    if args.proposals < 1:
        raise SystemExit("--proposals must be >= 1")
    if args.top_k < 1:
        raise SystemExit("--top-k must be >= 1")

    train_and_propose(args)


if __name__ == "__main__":
    main()
