"""Train a LightGBM stop gate for BC launch-vs-hold diagnostics.

Positive label is "launch" (BC stop label == 0). The saved gate can be passed to
the closed-loop probes with `--stop-gate` to override only the stop decision.
"""
import argparse
import json
import os
import random
import time
import warnings

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.metrics import roc_auc_score

from . import train_bc
from .stop_gate import stop_gate_features


def _iter_decision_batches(cache_paths, groups, batch_size, seed=0,
                           shuffle=True, max_decisions=None):
    seen = 0
    rng = np.random.default_rng(seed)
    for batch in train_bc._iter_packed_cached_batches(
            cache_paths, groups, batch_size, seed=seed, shuffle=shuffle):
        label_valid = batch["label_valid"]
        rows, steps = np.nonzero(label_valid)
        if rows.size == 0:
            continue
        order = np.arange(rows.size)
        if shuffle:
            rng.shuffle(order)
        if max_decisions is not None:
            remaining = max_decisions - seen
            if remaining <= 0:
                return
            order = order[:remaining]
        rows = rows[order]
        steps = steps[order]
        x = stop_gate_features(
            batch["planets"][rows],
            batch["planet_mask"][rows],
            batch["fleets"][rows],
            batch["fleet_mask"][rows],
            batch["glob"][rows],
            batch["edges"][rows],
            batch["step_scalars"][rows, steps],
        )
        y = (batch["stop"][rows, steps] == 0).astype(np.int8, copy=False)
        seen += int(rows.size)
        yield x, y


def _collect(cache_paths, groups, batch_size, seed, max_decisions, label):
    xs, ys = [], []
    t0 = time.time()
    for x, y in _iter_decision_batches(
            cache_paths, groups, batch_size, seed=seed, shuffle=True,
            max_decisions=max_decisions):
        xs.append(x)
        ys.append(y)
    if not xs:
        raise SystemExit(f"no {label} stop-gate decisions collected")
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    print(
        f"[{label}] decisions={len(y)} launch_rate={float(y.mean()):.3f} "
        f"features={x.shape[1]} elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return x, y


def _metrics(y, p, threshold):
    pred = p >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    out = {
        "threshold": float(threshold),
        "launch_precision": float(precision),
        "launch_recall": float(recall),
        "launch_f1": float(f1),
        "pred_launch_rate": float(pred.mean()),
    }
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
    else:
        out["auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def _threshold_sweep(y, p):
    rows = []
    for threshold in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        rows.append(_metrics(y, p, threshold))
    return rows


def _print_sweep(rows, prefix):
    print(f"\n{prefix} threshold sweep (positive=launch)")
    print(f"{'thr':>5s} {'prec':>7s} {'recall':>7s} {'f1':>7s} {'pred%':>7s}")
    for row in rows:
        print(
            f"{row['threshold']:5.2f} {100*row['launch_precision']:7.1f} "
            f"{100*row['launch_recall']:7.1f} {100*row['launch_f1']:7.1f} "
            f"{100*row['pred_launch_rate']:7.1f}"
        )


def _fit_lgbm(x_train, y_train, x_test, y_test, scale_pos_weight, seed):
    try:
        import lightgbm as lgb
    except Exception as exc:  # pragma: no cover - environment guard
        raise SystemExit(f"LightGBM is required for this diagnostic: {exc}") from exc

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_test, y_test)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def _predict_launch_prob(model, x):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names.*",
            category=UserWarning,
        )
        return model.predict_proba(x)[:, 1]


def main():
    ap = argparse.ArgumentParser(description="Train a tree BC stop gate")
    ap.add_argument("episodes_folder", nargs="?", default=None)
    ap.add_argument("--episodes", dest="folder", action="append", default=[],
                    help="Replay folder; can be supplied multiple times")
    ap.add_argument("--from-cache", action="store_true",
                    help="Use existing packed BC cache shards from --cache-dir")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--agent", default="winning")
    ap.add_argument("--min-teacher-games", type=int, default=2)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--hold-ratio", type=float, default=0.25)
    ap.add_argument("--strict-amount", action="store_true")
    ap.add_argument("--trust-replay-actions", action="store_true")
    ap.add_argument("--build-workers", type=int, default=1)
    ap.add_argument("--progress-every", type=int, default=5000)
    ap.add_argument("--cache-readonly", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--max-train-decisions", type=int, default=500_000)
    ap.add_argument("--max-test-decisions", type=int, default=200_000)
    ap.add_argument("--scale-pos-weight", type=float, default=None,
                    help="LightGBM positive-class weight. Default is hold/launch.")
    ap.add_argument("--sweep-scale-pos-weight", default="",
                    help="Comma-separated weights to evaluate after fitting separate gates.")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Launch-probability threshold for the primary report.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="rl/checkpoints/stop_gate_lgbm.joblib")
    args = ap.parse_args()

    if args.episodes_folder:
        args.folder.append(args.episodes_folder)
    if args.from_cache:
        cached = train_bc.prepare_cached_dataset_from_cache(
            cache_dir=args.cache_dir, agent=args.agent)
    else:
        folders = train_bc._resolve_episode_folders(args.folder)
        cached = train_bc.prepare_cached_dataset(
            folders, agent=args.agent,
            min_teacher_games=args.min_teacher_games,
            exclude=args.exclude,
            hold_ratio=args.hold_ratio,
            seed=args.seed,
            strict_amount=args.strict_amount,
            rebuild_cache=args.rebuild_cache,
            build_workers=args.build_workers,
            progress_every=args.progress_every,
            trust_replay_actions=args.trust_replay_actions,
            cache_dir=args.cache_dir,
            cache_readonly=args.cache_readonly,
        )
    train_groups, test_groups = train_bc.split_episode_groups(
        cached.episodes, test_frac=args.test_frac, seed=args.seed)
    train_paths = train_bc.cache_paths_for_groups(cached.cache_paths, train_groups)
    test_paths = train_bc.cache_paths_for_groups(cached.cache_paths, test_groups)
    if not all(path.endswith(".npz") for path in train_paths + test_paths):
        raise SystemExit("stop gate training requires packed .npz BC cache shards")

    random.seed(args.seed)
    np.random.seed(args.seed)
    x_train, y_train = _collect(
        train_paths, train_groups, args.batch_size, args.seed,
        args.max_train_decisions, "train")
    x_test, y_test = _collect(
        test_paths, test_groups, args.batch_size, args.seed + 1,
        args.max_test_decisions, "test")

    base_weight = ((len(y_train) - int(y_train.sum())) / max(1, int(y_train.sum())))
    scale_pos_weight = args.scale_pos_weight
    if scale_pos_weight is None:
        scale_pos_weight = float(base_weight)
    print(
        f"[fit] scale_pos_weight={scale_pos_weight:.3f} "
        f"(base hold/launch={base_weight:.3f})",
        flush=True,
    )
    model = _fit_lgbm(
        x_train, y_train, x_test, y_test, scale_pos_weight, args.seed)
    p_test = _predict_launch_prob(model, x_test)
    primary = _metrics(y_test, p_test, args.threshold)
    print(
        "\n[test] "
        f"auc={primary['auc']:.4f} pr_auc={primary['pr_auc']:.4f} "
        f"launch_precision={primary['launch_precision']:.3f} "
        f"launch_recall={primary['launch_recall']:.3f} "
        f"pred_launch_rate={primary['pred_launch_rate']:.3f}",
        flush=True,
    )
    sweep = _threshold_sweep(y_test, p_test)
    _print_sweep(sweep, "[test]")

    weight_sweep = []
    if args.sweep_scale_pos_weight:
        for raw in args.sweep_scale_pos_weight.split(","):
            weight = float(raw.strip())
            if weight <= 0:
                raise SystemExit("--sweep-scale-pos-weight values must be > 0")
            m = _fit_lgbm(x_train, y_train, x_test, y_test, weight, args.seed)
            p = _predict_launch_prob(m, x_test)
            row = _metrics(y_test, p, args.threshold)
            row["scale_pos_weight"] = weight
            weight_sweep.append(row)
        print(f"\nscale_pos_weight sweep at threshold={args.threshold:g}")
        print(f"{'weight':>8s} {'auc':>7s} {'prec':>7s} {'recall':>7s} {'pred%':>7s}")
        for row in weight_sweep:
            print(
                f"{row['scale_pos_weight']:8.3f} {row['auc']:7.3f} "
                f"{100*row['launch_precision']:7.1f} "
                f"{100*row['launch_recall']:7.1f} "
                f"{100*row['pred_launch_rate']:7.1f}"
            )

    metadata = {
        "kind": "lightgbm_stop_gate",
        "positive_label": "launch",
        "feature_builder": "rl.stop_gate.stop_gate_features",
        "scale_pos_weight": float(scale_pos_weight),
        "threshold": float(args.threshold),
        "train_decisions": int(len(y_train)),
        "test_decisions": int(len(y_test)),
        "train_launch_rate": float(y_train.mean()),
        "test_launch_rate": float(y_test.mean()),
        "test_metrics": primary,
        "threshold_sweep": sweep,
        "scale_pos_weight_sweep": weight_sweep,
        "cache_dir": cached.cache_dir,
        "agent": args.agent,
        "seed": args.seed,
    }
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, args.save)
    print(f"\n[save] {args.save}")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
