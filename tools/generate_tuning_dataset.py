#!/usr/bin/env python3
"""Generate append-only per-game tuning data for Orbit Wars constants.

The output is JSONL with one row per candidate/seed/side game. This script is
only a data logger; final candidate judgment still belongs to the real harness.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from main_agent import constants
from test_agent import DEFAULT_BASELINE, NEW_AGENT, SNAPSHOT_TURNS
from tools import tune_constants

GENERATOR_VERSION = 1


def _json_dumps(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _candidate_id(overrides):
    if not overrides:
        return "current"
    raw = _json_dumps(overrides).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _file_hash(path):
    path = REPO_ROOT / path
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _tree_hash(root):
    root = REPO_ROOT / root
    digest = hashlib.sha256()
    if not root.exists():
        return None
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _constants_schema_hash(batch_names):
    schema = {
        batch_name: list(constants.TUNING_BATCHES[batch_name])
        for batch_name in batch_names
    }
    return hashlib.sha256(_json_dumps(schema).encode("utf-8")).hexdigest()[:16]


def _load_overrides_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "overrides" in data:
        data = data["overrides"]
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object or an object with 'overrides'")
    return data


def _existing_keys(path):
    keys = set()
    if not path.exists():
        return keys
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            keys.add(_row_key(row))
    return keys


def _row_key(row):
    return (
        row.get("candidate_id"),
        row.get("split"),
        row.get("seed"),
        row.get("side"),
        row.get("baseline"),
        row.get("turns"),
    )


def _job_key(candidate_id, split, seed, side, baseline, turns):
    return (candidate_id, split, seed, side, baseline, turns)


def _outcome_for_reward(reward):
    if reward is None:
        return "draw"
    if reward > 0:
        return "win"
    if reward < 0:
        return "loss"
    return "draw"


def _delta(values, new_idx, opp_idx):
    if values[new_idx] == -1 or values[opp_idx] == -1:
        return None
    return values[new_idx] - values[opp_idx]


def _result_payload(data, new_idx, opp_idx, turns):
    if data.get("error"):
        return {
            "error": data["error"],
            "terminal": False,
            "stalled": False,
            "truncated": False,
            "win": 0,
            "loss": 0,
            "draw": 0,
            "reward": None,
            "raw_outcome": "error",
            "statuses": [],
            "game_len": None,
            "ship_delta": None,
            "planet_delta": None,
            "prod_delta": None,
            "accumulated": None,
        }, {}

    reward = data["rewards"][new_idx]
    outcome = _outcome_for_reward(reward)
    terminal = tune_constants._is_terminal_game(data, turns)
    stalled = tune_constants._is_stall_game(data)
    snapshots = {}
    for turn, snap in data["snapshots"].items():
        available = data["game_len"] >= turn
        snapshots[str(turn)] = {
            "available": available,
            "ship_delta": _delta(snap["ships"], new_idx, opp_idx) if available else None,
            "planet_delta": _delta(snap["planets"], new_idx, opp_idx) if available else None,
            "prod_delta": _delta(snap["production"], new_idx, opp_idx) if available else None,
        }

    result = {
        "error": None,
        "terminal": terminal,
        "stalled": stalled,
        "truncated": not terminal,
        "win": 1 if outcome == "win" else 0,
        "loss": 1 if outcome == "loss" else 0,
        "draw": 1 if outcome == "draw" else 0,
        "reward": reward,
        "raw_outcome": outcome,
        "statuses": data["statuses"],
        "game_len": data["game_len"],
        "ship_delta": _delta(data["ships"], new_idx, opp_idx),
        "planet_delta": _delta(data["planets"], new_idx, opp_idx),
        "prod_delta": _delta(data["production"], new_idx, opp_idx),
        "accumulated": data["accumulated"] if new_idx == 0 else -data["accumulated"],
    }
    return result, snapshots


def _build_row(job, data, metadata):
    (
        run_id,
        batch_label,
        split,
        candidate_id,
        overrides,
        seed,
        new_is_p1,
        baseline,
        turns,
    ) = job
    new_idx = 1 if new_is_p1 else 0
    opp_idx = 1 - new_idx
    side = "new=P1" if new_is_p1 else "new=P0"
    result, snapshots = _result_payload(data, new_idx, opp_idx, turns)
    return {
        "run_id": run_id,
        "generator_version": GENERATOR_VERSION,
        "candidate_id": candidate_id,
        "batch": batch_label,
        "split": split,
        "seed": seed,
        "side": side,
        "baseline": baseline,
        "agent_ref": NEW_AGENT,
        "turns": turns,
        "overrides": overrides,
        "result": result,
        "snapshots": snapshots,
        "metadata": metadata,
    }


def _run_candidate_jobs(candidate_and_metadata):
    candidate_jobs, metadata = candidate_and_metadata
    if not candidate_jobs:
        return []

    first_job = candidate_jobs[0]
    overrides = first_job[4]
    tune_constants._clear_agent_modules()

    rows = []
    for job in candidate_jobs:
        (
            _run_id,
            _batch_label,
            _split,
            _candidate_id,
            _overrides,
            seed,
            new_is_p1,
            baseline,
            turns,
        ) = job
        agents = [baseline, NEW_AGENT] if new_is_p1 else [NEW_AGENT, baseline]
        data = tune_constants.run_episode_with_overrides(
            agents, seed, overrides, debug=False, turns=turns
        )
        rows.append(_build_row(job, data, metadata))
    return rows


def _candidate_task_groups(jobs, games_per_task):
    groups = {}
    order = []
    for job in jobs:
        candidate_id = job[3]
        if candidate_id not in groups:
            groups[candidate_id] = []
            order.append(candidate_id)
        groups[candidate_id].append(job)
    task_groups = []
    for candidate_id in order:
        candidate_jobs = groups[candidate_id]
        for start in range(0, len(candidate_jobs), games_per_task):
            task_groups.append(candidate_jobs[start:start + games_per_task])
    return task_groups


def _candidate_overrides(args):
    rng = random.Random(args.random_seed)
    candidates = []

    if args.include_current:
        candidates.append({})
    for path in args.include_overrides or ():
        candidates.append(_load_overrides_file(path))
    for _ in range(args.candidates):
        candidates.append(tune_constants.sample_overrides(args.batch, rng))

    seen = set()
    unique = []
    for overrides in candidates:
        cid = _candidate_id(overrides)
        if cid in seen:
            continue
        seen.add(cid)
        unique.append((cid, overrides))
    return unique


def _default_output(batch_names):
    if len(batch_names) == 1:
        stem = batch_names[0]
    else:
        stem = "mixed"
    return REPO_ROOT / "tools" / "tuning_data" / f"{stem}.jsonl"


def generate_dataset(args):
    output = Path(args.output) if args.output else _default_output(args.batch)
    if not output.is_absolute():
        output = REPO_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    split_seeds = tune_constants.SEED_SPLITS[args.split]
    batch_label = "+".join(args.batch)
    run_id = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    metadata = {
        "agent_code_hash": _tree_hash("main_agent"),
        "agent_wrapper_hash": _file_hash(NEW_AGENT),
        "baseline_hash": _file_hash(args.baseline),
        "harness_hash": _file_hash("test_agent.py"),
        "constants_schema_hash": _constants_schema_hash(args.batch),
        "snapshot_turns": list(SNAPSHOT_TURNS),
    }

    existing = _existing_keys(output)
    jobs = []
    skipped = 0
    for candidate_id, overrides in _candidate_overrides(args):
        for seed in split_seeds:
            for new_is_p1 in (False, True):
                side = "new=P1" if new_is_p1 else "new=P0"
                key = _job_key(candidate_id, args.split, seed, side, args.baseline, args.turns)
                if key in existing:
                    skipped += 1
                    continue
                jobs.append((
                    run_id,
                    batch_label,
                    args.split,
                    candidate_id,
                    overrides,
                    seed,
                    new_is_p1,
                    args.baseline,
                    args.turns,
                ))

    if args.dry_run:
        print(f"output={output}")
        print(f"new_rows={len(jobs)} skipped_existing={skipped}")
        print(json.dumps({"metadata": metadata}, indent=2, sort_keys=True))
        return

    workers = args.workers or min(len(jobs), os.cpu_count() or 4) or 1
    task_groups = _candidate_task_groups(jobs, args.chunk_size)
    print(
        f"starting candidate-level generation: rows={len(jobs)} "
        f"candidates={len(set(job[3] for job in jobs))} "
        f"tasks={len(task_groups)} games_per_task={args.chunk_size} "
        f"workers={workers} output={output}",
        flush=True,
    )
    written = 0
    with open(output, "a", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_run_candidate_jobs, (candidate_jobs, metadata))
                for candidate_jobs in task_groups
            ]
            for future in as_completed(futures):
                rows = future.result()
                for row in rows:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                written += len(rows)
                if written % args.progress_every == 0 or written >= len(jobs):
                    print(f"wrote {written}/{len(jobs)} rows -> {output}")

    print(f"done: wrote={written} skipped_existing={skipped} output={output}")


def main():
    parser = argparse.ArgumentParser(description="Generate Orbit Wars tuning JSONL data")
    parser.add_argument("--batch", action="append", choices=sorted(constants.TUNING_BATCHES), required=True)
    parser.add_argument("--split", choices=sorted(tune_constants.SEED_SPLITS), default="tune")
    parser.add_argument("--candidates", type=int, default=100, help="Random candidates to sample")
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--turns", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=1729)
    parser.add_argument("--output", help="JSONL output path; defaults to tools/tuning_data/<batch>.jsonl")
    parser.add_argument("--include-current", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-overrides", action="append", help="JSON override file to include; repeatable")
    parser.add_argument("--chunk-size", type=int, default=10, help="Games per worker task within each candidate")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.candidates < 0:
        raise SystemExit("--candidates must be >= 0")
    if args.progress_every < 1:
        raise SystemExit("--progress-every must be >= 1")
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be >= 1")

    generate_dataset(args)


if __name__ == "__main__":
    main()
