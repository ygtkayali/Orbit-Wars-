"""Behavior-cloning warm start for the RL strategic policy.

This is the Phase-2 bridge from offline replay analysis to a trainable policy:
logged Kaggle moves are inverted into the frozen structured action contract
STOP -> source -> target -> amount, then a small masked torch policy is trained
to imitate those decisions.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import math
import os
import pickle
import random
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config, contract
from .featurize import featurize
from .masks import TurnMasker
from .offline import episodes, invert, phase, teachers
from .state import GameState
from .tactical import TacticalView

_CACHE_DIR = os.path.join(os.path.dirname(__file__), "offline", "cache")
_PACKED_CACHE_VERSION = "packed-1"
_PACKED_ARRAY_KEYS = (
    "planets", "planet_mask", "fleets", "fleet_mask", "glob", "edges",
    "phases", "label_valid", "stop", "source", "target", "amount",
    "source_mask", "target_mask", "amount_mask", "step_committed",
    "step_inbound", "step_scalars",
)
_PACKED_STEP_KEYS = {
    "label_valid", "stop", "source", "target", "amount",
    "source_mask", "target_mask", "amount_mask", "step_committed",
    "step_inbound", "step_scalars",
}
_PACKED_PAD_VALUES = {
    "source": -1,
    "target": -1,
    "amount": -1,
}

# Dataset-format version: bump whenever the per-example fields change so stale
# pickles auto-miss the cache (the obs/feature CONTRACT_VERSION is unchanged).
_BC_DATASET_VERSION = "step-state-shards-3"


@dataclass
class DecisionLabel:
    stop: int
    source: int | None = None
    target: int | None = None
    amount: int | None = None
    source_mask: np.ndarray | None = None
    target_mask: np.ndarray | None = None
    amount_mask: np.ndarray | None = None
    # autoregressive per-step state, snapshot at decision time (before confirm):
    #   step_committed: float32[P_MAX] -- ships committed this turn from each
    #     planet as a fraction of its ships (1.0 == emptied); feeds the source head.
    #   step_inbound:   float32[P_MAX] -- ships committed this turn *at* each
    #     planet, log1p/SHIPS_LOG_REF normalized; feeds the target head (opt-in,
    #     --target-inbound) so a turn reinforces one target instead of redrawing.
    #   step_scalars:   float32[2] -- [n_launched / K_MAX_LAUNCHES,
    #     log1p(remaining spare) / log(SHIPS_LOG_REF)]; feeds the stop head.
    step_committed: np.ndarray | None = None
    step_inbound: np.ndarray | None = None
    step_scalars: np.ndarray | None = None


@dataclass
class BCExample:
    episode: str
    phase: str
    planets: np.ndarray
    planet_mask: np.ndarray
    fleets: np.ndarray
    fleet_mask: np.ndarray
    glob: np.ndarray
    edges: np.ndarray
    labels: list[DecisionLabel]


@dataclass
class BuildStats:
    records_seen: int = 0
    examples: int = 0
    launches: int = 0
    holds: int = 0
    skipped_bad_action: int = 0
    skipped_unmapped_target: int = 0
    skipped_unbucketed_amount: int = 0
    skipped_unconfirmed: int = 0
    approximated_amount: int = 0


@dataclass
class CachedDataset:
    cache_dir: str
    cache_paths: list
    stats: BuildStats
    selected_agent: str | None
    winning_only: bool
    episodes: set


_BUILD_STAT_FIELDS = tuple(BuildStats.__dataclass_fields__)


def _as_bool_array(values, size):
    arr = np.zeros(size, dtype=bool)
    arr[:len(values)] = values
    return arr


def _amount_bucket(gs, src, tgt, ships, available, strict=False):
    """Return the closest amount bucket if it plausibly explains `ships`."""
    from .masks import resolve_amount

    best = None
    for bucket in range(config.N_AMOUNT_BUCKETS):
        resolved = resolve_amount(gs, src, tgt, bucket, available)
        if resolved <= 0:
            continue
        diff = abs(resolved - ships)
        if best is None or diff < best[0]:
            best = (diff, bucket)
    if best is None:
        return None, False
    tolerance = max(1, int(round(0.02 * max(1, ships))))
    if best[0] <= tolerance:
        return best[1], False
    if strict:
        return None, False
    return best[1], True


def _best_teacher(folders, min_games=1, exclude=()):
    exclude = set(exclude or ())
    merged = {}
    for folder in folders:
        for name, s in teachers.agent_stats(folder).items():
            if name in exclude:
                continue
            row = merged.setdefault(name, {"games": 0, "wins": 0, "decisive_sum": 0.0})
            row["games"] += s["games"]
            row["wins"] += s["wins"]
            row["decisive_sum"] += s["avg_decisiveness_of_wins"] * s["wins"]
    candidates = []
    for name, s in merged.items():
        if s["games"] < min_games:
            continue
        winrate = s["wins"] / s["games"] if s["games"] else 0.0
        decisive = s["decisive_sum"] / s["wins"] if s["wins"] else 0.0
        candidates.append((name, winrate * decisive, s["games"]))
    if not candidates:
        return None
    return max(candidates, key=lambda x: (x[1], x[2]))[0]


def _agent_filter(folders, agent, min_teacher_games, exclude):
    if agent == "winning":
        return None, True
    if agent == "all":
        return None, False
    if agent == "auto":
        selected = _best_teacher(
            folders, min_games=min_teacher_games, exclude=exclude)
        if selected is None:
            raise SystemExit("no BC teacher matched -- lower --min-teacher-games or use --agent all")
        return selected, False
    return agent, False


def _cache_signature(agent, selected_agent, winning_only, hold_ratio,
                     seed, strict_amount, trust_replay_actions=False):
    selected = selected_agent or "none"
    fields = [
        f"contract={config.CONTRACT_VERSION}", f"fmt={_BC_DATASET_VERSION}",
        f"agent={agent}", f"selected={selected}",
        f"winning={winning_only}", f"hold={hold_ratio}",
        f"seed={seed}", f"strict={strict_amount}",
    ]
    if trust_replay_actions:
        fields.append("trust_replay=True")
    material = "|".join(fields)
    return hashlib.sha1(material.encode()).hexdigest()[:16]


def _resolve_episode_folders(folder):
    raw_items = folder if isinstance(folder, (list, tuple)) else [folder]
    raw_items = [item for item in raw_items if item]
    if not raw_items:
        raw_items = ["orbit-wars-episodes-*"]
    folders = []
    for raw in raw_items:
        matches = sorted(path for path in glob.glob(raw) if os.path.isdir(path))
        folders.extend(matches if matches else [raw])
    folders = sorted(dict.fromkeys(folders))
    missing = [path for path in folders if not os.path.isdir(path)]
    if missing:
        raise SystemExit(f"episode folder(s) not found: {', '.join(missing)}")
    return folders


def _episode_paths(folders):
    out = []
    for folder in folders:
        out.extend(glob.glob(os.path.join(folder, "*.json")))
    return sorted(out)


def _episode_cache_path(cache_dir, path):
    stem = os.path.splitext(os.path.basename(path))[0]
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem).strip("._")
    if not safe:
        safe = hashlib.sha1(os.path.basename(path).encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"{safe}.npz")


def _legacy_episode_cache_path(cache_dir, path):
    try:
        st = os.stat(path)
    except OSError:
        stamp = "missing"
    else:
        stamp = f"{os.path.basename(path)}:{st.st_size}:{st.st_mtime_ns}"
    digest = hashlib.sha1(stamp.encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"{digest}.pkl")


def _default_bc_cache_root():
    return os.path.join(_CACHE_DIR, "bc_train")


def _expand_path(path):
    return os.path.abspath(os.path.expandvars(os.path.expanduser(path)))


def _has_cache_shards(path):
    if not os.path.isdir(path):
        return False
    return bool(glob.glob(os.path.join(path, "*.npz")) or
                glob.glob(os.path.join(path, "*.pkl")))


def _resolve_bc_cache_dir(cache_root, signature):
    root = _expand_path(cache_root) if cache_root else _default_bc_cache_root()
    for candidate in (
            os.path.join(root, signature),
            os.path.join(root, "bc_train", signature),
            root):
        if _has_cache_shards(candidate):
            return candidate
    if os.path.basename(root) == signature:
        return root
    return os.path.join(root, signature)


def _readonly_cache_miss(cache_dir, todo):
    preview = ", ".join(os.path.basename(path) for path in todo[:5])
    if len(todo) > 5:
        preview += ", ..."
    raise SystemExit(
        f"[cache] missing {len(todo)} episode shard(s) under {cache_dir} "
        f"and --cache-readonly is set; first missing: {preview}")


def _resolve_existing_cache_dir(cache_root):
    root = _expand_path(cache_root) if cache_root else _default_bc_cache_root()
    candidates = [root, os.path.join(root, "bc_train")]
    for base in list(candidates):
        if os.path.isdir(base):
            candidates.extend(
                os.path.join(base, name)
                for name in sorted(os.listdir(base))
                if os.path.isdir(os.path.join(base, name))
            )
    for candidate in dict.fromkeys(candidates):
        if _has_cache_shards(candidate):
            return candidate
    raise SystemExit(f"BC cache shard directory not found under {root}")


def _cache_paths_in_dir(cache_dir):
    paths = []
    paths.extend(glob.glob(os.path.join(cache_dir, "*.npz")))
    paths.extend(glob.glob(os.path.join(cache_dir, "*.pkl")))
    return sorted(dict.fromkeys(paths))


class _CompatUnpickler(pickle.Unpickler):
    """Read old shards written by running train_bc as a script."""

    _MAIN_TYPES = {
        "BCExample": BCExample,
        "DecisionLabel": DecisionLabel,
        "BuildStats": BuildStats,
    }

    def find_class(self, module, name):
        if module == "__main__" and name in self._MAIN_TYPES:
            return self._MAIN_TYPES[name]
        return super().find_class(module, name)


def _load_cache(cache_path):
    if cache_path.endswith(".npz"):
        return _load_packed_cache(cache_path)
    return _load_pickle_cache(cache_path)


def _load_pickle_cache(cache_path):
    try:
        with open(cache_path, "rb") as fh:
            return _CompatUnpickler(fh).load()
    except FileNotFoundError:
        return None


def _save_cache(cache_path, examples, stats, complete):
    if cache_path.endswith(".npz"):
        _save_packed_cache(cache_path, examples, stats, complete)
    else:
        _save_pickle_cache(cache_path, examples, stats, complete)


def _save_pickle_cache(cache_path, examples, stats, complete):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "wb") as fh:
        pickle.dump(
            {"examples": examples, "stats": stats, "complete": complete},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp_path, cache_path)


def _packed_empty(shape, dtype):
    return np.zeros(shape, dtype=dtype)


def _examples_to_packed(examples, stats, complete):
    n = len(examples)
    max_steps = max((len(ex.labels) for ex in examples), default=0)
    packed = {
        "cache_version": np.array(_PACKED_CACHE_VERSION),
        "complete": np.array(1 if complete else 0, dtype=np.int8),
        "max_steps": np.array(max_steps, dtype=np.int16),
        "stat_names": np.array(_BUILD_STAT_FIELDS, dtype="U32"),
        "stat_values": np.array(
            [getattr(stats, name) for name in _BUILD_STAT_FIELDS],
            dtype=np.int64,
        ),
        "episodes": np.array([ex.episode for ex in examples], dtype="U128"),
        "phases": np.array([ex.phase for ex in examples], dtype="U16"),
    }
    if n:
        packed.update({
            "planets": np.stack([ex.planets for ex in examples]).astype(np.float32, copy=False),
            "planet_mask": np.stack([ex.planet_mask for ex in examples]).astype(bool, copy=False),
            "fleets": np.stack([ex.fleets for ex in examples]).astype(np.float32, copy=False),
            "fleet_mask": np.stack([ex.fleet_mask for ex in examples]).astype(bool, copy=False),
            "glob": np.stack([ex.glob for ex in examples]).astype(np.float32, copy=False),
            "edges": np.stack([ex.edges for ex in examples]).astype(np.float32, copy=False),
        })
    else:
        packed.update({
            "planets": _packed_empty((0, config.P_MAX, contract.DP), np.float32),
            "planet_mask": _packed_empty((0, config.P_MAX), bool),
            "fleets": _packed_empty((0, config.F_MAX, contract.DF), np.float32),
            "fleet_mask": _packed_empty((0, config.F_MAX), bool),
            "glob": _packed_empty((0, contract.DG), np.float32),
            "edges": _packed_empty((0, config.P_MAX, config.P_MAX, contract.DE), np.float32),
        })

    label_valid = _packed_empty((n, max_steps), bool)
    stop = _packed_empty((n, max_steps), np.int8)
    source = np.full((n, max_steps), -1, dtype=np.int16)
    target = np.full((n, max_steps), -1, dtype=np.int16)
    amount = np.full((n, max_steps), -1, dtype=np.int16)
    source_mask = _packed_empty((n, max_steps, config.P_MAX), bool)
    target_mask = _packed_empty((n, max_steps, config.P_MAX), bool)
    amount_mask = _packed_empty((n, max_steps, config.N_AMOUNT_BUCKETS), bool)
    step_committed = _packed_empty((n, max_steps, config.P_MAX), np.float32)
    step_inbound = _packed_empty((n, max_steps, config.P_MAX), np.float32)
    step_scalars = _packed_empty((n, max_steps, 2), np.float32)

    for i, ex in enumerate(examples):
        for j, d in enumerate(ex.labels):
            label_valid[i, j] = True
            stop[i, j] = int(d.stop)
            if d.source is not None:
                source[i, j] = int(d.source)
            if d.target is not None:
                target[i, j] = int(d.target)
            if d.amount is not None:
                amount[i, j] = int(d.amount)
            if d.source_mask is not None:
                source_mask[i, j] = d.source_mask
            if d.target_mask is not None:
                target_mask[i, j] = d.target_mask
            if d.amount_mask is not None:
                amount_mask[i, j] = d.amount_mask
            if d.step_committed is not None:
                step_committed[i, j] = d.step_committed
            if d.step_inbound is not None:
                step_inbound[i, j] = d.step_inbound
            if d.step_scalars is not None:
                step_scalars[i, j] = d.step_scalars

    packed.update({
        "label_valid": label_valid,
        "stop": stop,
        "source": source,
        "target": target,
        "amount": amount,
        "source_mask": source_mask,
        "target_mask": target_mask,
        "amount_mask": amount_mask,
        "step_committed": step_committed,
        "step_inbound": step_inbound,
        "step_scalars": step_scalars,
    })
    return packed


def _packed_to_payload(data):
    stats = BuildStats(**{
        str(name): int(value)
        for name, value in zip(data["stat_names"], data["stat_values"])
    })
    step_inbound = (
        data["step_inbound"]
        if "step_inbound" in data.files
        else np.zeros(data["label_valid"].shape + (config.P_MAX,), dtype=np.float32)
    )
    examples = []
    n = int(data["planets"].shape[0])
    for i in range(n):
        labels = []
        valid = data["label_valid"][i]
        for j in range(int(valid.sum())):
            labels.append(DecisionLabel(
                stop=int(data["stop"][i, j]),
                source=None if data["source"][i, j] < 0 else int(data["source"][i, j]),
                target=None if data["target"][i, j] < 0 else int(data["target"][i, j]),
                amount=None if data["amount"][i, j] < 0 else int(data["amount"][i, j]),
                source_mask=data["source_mask"][i, j].copy(),
                target_mask=data["target_mask"][i, j].copy(),
                amount_mask=data["amount_mask"][i, j].copy(),
                step_committed=data["step_committed"][i, j].copy(),
                step_inbound=step_inbound[i, j].copy(),
                step_scalars=data["step_scalars"][i, j].copy(),
            ))
        examples.append(BCExample(
            episode=str(data["episodes"][i]),
            phase=str(data["phases"][i]),
            planets=data["planets"][i].copy(),
            planet_mask=data["planet_mask"][i].copy(),
            fleets=data["fleets"][i].copy(),
            fleet_mask=data["fleet_mask"][i].copy(),
            glob=data["glob"][i].copy(),
            edges=data["edges"][i].copy(),
            labels=labels,
        ))
    return {"examples": examples, "stats": stats, "complete": bool(int(data["complete"]))}


def _load_packed_cache(cache_path):
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            return _packed_to_payload(data)
    except FileNotFoundError:
        return None


def _load_cache_meta(cache_path):
    if cache_path.endswith(".npz"):
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                stats = BuildStats(**{
                    str(name): int(value)
                    for name, value in zip(data["stat_names"], data["stat_values"])
                })
                return {
                    "stats": stats,
                    "complete": bool(int(data["complete"])),
                    "episodes": set(str(x) for x in data["episodes"]),
                    "examples": int(data["episodes"].shape[0]),
                }
        except FileNotFoundError:
            return None
    payload = _load_cache(cache_path)
    if payload is None:
        return None
    return {
        "stats": payload["stats"],
        "complete": payload.get("complete", True),
        "episodes": {ex.episode for ex in payload["examples"]},
        "examples": len(payload["examples"]),
    }


def _count_cache_examples(cache_path, groups):
    if cache_path.endswith(".npz"):
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                return sum(1 for episode in data["episodes"] if str(episode) in groups)
        except FileNotFoundError:
            return 0
    payload = _load_cache(cache_path)
    if payload is None:
        return 0
    return sum(1 for ex in payload["examples"] if ex.episode in groups)


def _save_packed_cache(cache_path, examples, stats, complete):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    packed = _examples_to_packed(examples, stats, complete)
    tmp_path = f"{cache_path}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **packed)
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _load_episode_cache(cache_path, legacy_path=None, promote=True):
    payload = _load_cache(cache_path)
    if payload is not None:
        return payload
    if legacy_path is None:
        return None
    payload = _load_cache(legacy_path)
    if payload is not None and promote and cache_path.endswith(".npz"):
        _save_cache(
            cache_path,
            payload.get("examples", []),
            payload.get("stats", BuildStats()),
            payload.get("complete", True),
        )
    return payload


def _merge_stats(total, part):
    for key, value in part.__dict__.items():
        setattr(total, key, getattr(total, key) + value)


def _snapshot_step_state(gs, masker):
    """Per-step autoregressive state at the current point in the turn's replay.

    `step_committed[r]` = ships committed so far from planet at row `r`, as a
    fraction of that planet's ships (1.0 == emptied); zero for rows that are not
    my planets. `step_inbound[r]` = ships committed so far *at* planet `r` this
    turn (any target, not just mine), log1p/SHIPS_LOG_REF normalized -- the
    target head's in-turn focus signal. `step_scalars` = [n_launched /
    K_MAX_LAUNCHES, log1p(total spare) / log(SHIPS_LOG_REF)]. The remaining-spare
    term is the honest decode-time value (full spare before any launch), so a
    no-ships hold and a finished-launching hold are distinguishable."""
    committed = np.zeros(config.P_MAX, dtype=np.float32)
    total_avail = 0
    for r, pid in enumerate(masker.planet_ids):
        if pid < 0:
            continue
        p = gs.planet_by_id.get(int(pid))
        if p is None or p.owner != gs.player:
            continue
        committed[r] = masker.committed.get(int(pid), 0) / max(1.0, float(p.ships))
        total_avail += masker.available(p)
    inbound = np.asarray(masker.inbound_by_row(), dtype=np.float32)
    np.log1p(inbound, out=inbound)
    inbound /= math.log(config.SHIPS_LOG_REF)
    scalars = np.array([
        len(masker.launches) / config.K_MAX_LAUNCHES,
        math.log1p(max(0, total_avail)) / math.log(config.SHIPS_LOG_REF),
    ], dtype=np.float32)
    return committed, inbound, scalars


def _record_rng(seed, rec):
    raw = "|".join([
        str(seed),
        str(rec.get("episode_id")),
        str(rec.get("turn")),
        str(rec.get("seat")),
        str(rec.get("agent")),
    ])
    return random.Random(int(hashlib.sha1(raw.encode()).hexdigest()[:16], 16))


def _record_worker(args):
    rec, hold_ratio, seed, strict_amount, trust_replay_actions = args
    stats = BuildStats(records_seen=1)
    ex = _record_to_example(
        rec, _record_rng(seed, rec), hold_ratio, stats, strict_amount,
        trust_replay_actions)
    return ex, stats


def _file_to_examples(path, agent_filter, winning_only, hold_ratio, seed,
                      strict_amount, max_records=None, trust_replay_actions=False):
    examples = []
    stats = BuildStats()
    records = episodes.iter_file_records(
        path, agent_filter=agent_filter, drop_draws=True, actions_only=False)
    for rec in records:
        if max_records is not None and stats.records_seen >= max_records:
            break
        if winning_only and rec["y"] != 1.0:
            stats.records_seen += 1
            continue
        ex, part = _record_worker(
            (rec, hold_ratio, seed, strict_amount, trust_replay_actions))
        _merge_stats(stats, part)
        if ex is not None:
            examples.append(ex)
    return examples, stats


def _build_episode_cache(args):
    (path, cache_path, agent_filter, winning_only, hold_ratio, seed,
     strict_amount, trust_replay_actions) = args
    examples, stats = _file_to_examples(
        path, agent_filter, winning_only, hold_ratio, seed, strict_amount,
        trust_replay_actions=trust_replay_actions)
    _save_cache(cache_path, examples, stats, complete=True)
    return cache_path, stats.records_seen, len(examples)


def _record_to_example(rec, hold_rng, hold_ratio, stats, strict_amount,
                       trust_replay_actions=False):
    action = rec.get("action") or []
    if not action and hold_rng.random() > hold_ratio:
        return None

    gs = GameState(rec["obs"])
    view = TacticalView.from_gamestate(gs)
    tensors = featurize(gs, view)
    row_of = {int(pid): row for row, pid in enumerate(tensors.planet_ids) if pid >= 0}
    masker = TurnMasker(gs, tensors)
    labels = []

    if not action:
        committed, inbound, scalars = _snapshot_step_state(gs, masker)
        labels.append(DecisionLabel(
            stop=1, step_committed=committed, step_inbound=inbound,
            step_scalars=scalars))
        stats.holds += 1
    else:
        for mv in action:
            if not mv or len(mv) < 3:
                stats.skipped_bad_action += 1
                return None
            from_id = int(mv[0])
            ships = int(mv[2])
            src_row = row_of.get(from_id)
            src = gs.planet_by_id.get(from_id)
            if src_row is None or src is None or src.owner != gs.player:
                stats.skipped_bad_action += 1
                return None
            target_id = invert.first_hit_planet(gs, from_id, float(mv[1]), ships)
            target_row = row_of.get(target_id) if target_id is not None else None
            if target_row is None or target_id in gs.comet_planet_ids:
                stats.skipped_unmapped_target += 1
                return None
            tgt = gs.planet_by_id.get(target_id)
            available = masker.available(src)
            bucket, approximated = _amount_bucket(
                gs, src, tgt, ships, available, strict=strict_amount)
            if bucket is None:
                stats.skipped_unbucketed_amount += 1
                return None
            stats.approximated_amount += int(approximated)

            source_mask = _as_bool_array(masker.source_mask(), config.P_MAX)
            target_mask = _as_bool_array(masker.target_mask(src_row), config.P_MAX)
            amount_mask = _as_bool_array(
                masker.amount_mask(src_row, target_row), config.N_AMOUNT_BUCKETS)
            if not (source_mask[src_row] and target_mask[target_row] and amount_mask[bucket]):
                stats.skipped_bad_action += 1
                return None

            committed, inbound, scalars = _snapshot_step_state(gs, masker)
            labels.append(DecisionLabel(
                stop=0, source=src_row, target=target_row, amount=bucket,
                source_mask=source_mask, target_mask=target_mask,
                amount_mask=amount_mask,
                step_committed=committed, step_inbound=inbound,
                step_scalars=scalars,
            ))
            if trust_replay_actions:
                committed_send = masker.commit(src_row, target_row, bucket)
            else:
                committed_send = masker.confirm(src_row, target_row, bucket)
            if committed_send <= 0:
                stats.skipped_unconfirmed += 1
                return None
            stats.launches += 1
        committed, inbound, scalars = _snapshot_step_state(gs, masker)
        labels.append(DecisionLabel(
            stop=1, step_committed=committed, step_inbound=inbound,
            step_scalars=scalars))

    stats.examples += 1
    return BCExample(
        episode=rec["episode_id"],
        phase=phase.game_phase(gs),
        planets=tensors.planets,
        planet_mask=tensors.planet_mask,
        fleets=tensors.fleets,
        fleet_mask=tensors.fleet_mask,
        glob=tensors.glob,
        edges=tensors.edges,
        labels=labels,
    )


def build_examples(folder, agent="winning", min_teacher_games=2, exclude=(),
                   hold_ratio=0.25, max_records=None, seed=0,
                   strict_amount=False, use_cache=True, rebuild_cache=False,
                   build_workers=1, progress_every=5000, cache_save_every=1000,
                   trust_replay_actions=False, cache_dir=None,
                   cache_readonly=False):
    """Build in-memory BC examples from replay records.

    The persistent cache is one shard per replay file under a builder-signature
    directory. Adding a replay computes only that missing shard; deleting one
    stops loading its shard because only current folder paths are enumerated.
    """
    del cache_save_every  # Kept for CLI compatibility with older invocations.
    folders = _resolve_episode_folders(folder)
    agent_filter, winning_only = _agent_filter(folders, agent, min_teacher_games, exclude)
    examples = []
    stats = BuildStats()
    paths = _episode_paths(folders)
    t0 = time.time()

    if max_records is not None:
        if use_cache:
            print("[cache] bypassed for --max-records smoke build", flush=True)
        for path in paths:
            remaining = max_records - stats.records_seen
            if remaining <= 0:
                break
            part_examples, part_stats = _file_to_examples(
                path, agent_filter, winning_only, hold_ratio, seed,
                strict_amount, max_records=remaining,
                trust_replay_actions=trust_replay_actions)
            examples.extend(part_examples)
            _merge_stats(stats, part_stats)
            if progress_every and stats.records_seen % progress_every == 0:
                print(f"[build] records={stats.records_seen} examples={len(examples)} "
                      f"launches={stats.launches} elapsed={time.time() - t0:.1f}s",
                      flush=True)
        return examples, stats, agent_filter, winning_only

    signature = _cache_signature(
        agent, agent_filter, winning_only, hold_ratio, seed, strict_amount,
        trust_replay_actions)
    cache_dir = _resolve_bc_cache_dir(cache_dir, signature)
    cache_of = {path: _episode_cache_path(cache_dir, path) for path in paths}
    legacy_cache_of = {path: _legacy_episode_cache_path(cache_dir, path) for path in paths}
    todo = []

    if use_cache:
        for path in paths:
            cache_path = cache_of[path]
            if rebuild_cache or not os.path.exists(cache_path):
                payload = None if rebuild_cache else _load_episode_cache(
                    cache_path, legacy_cache_of[path])
                if payload is None:
                    todo.append(path)
                    continue
            else:
                payload = _load_cache(cache_path)
            if payload is None or not payload.get("complete", True):
                todo.append(path)
                continue
            shard_examples = payload["examples"]
            examples.extend(shard_examples)
            _merge_stats(stats, payload["stats"])
        print(f"[cache] loaded {len(paths) - len(todo)}/{len(paths)} episode shards "
              f"from {cache_dir} in {time.time() - t0:.1f}s", flush=True)
    else:
        todo = paths

    def load_built_shard(cache_path):
        payload = _load_cache(cache_path)
        if payload is None:
            return
        examples.extend(payload["examples"])
        _merge_stats(stats, payload["stats"])

    if todo:
        if use_cache and cache_readonly:
            _readonly_cache_miss(cache_dir, todo)
        print(f"[cache] building {len(todo)} episode shard(s)", flush=True)
        if use_cache and build_workers > 1 and len(todo) > 1:
            jobs = [
                (path, cache_of[path], agent_filter, winning_only,
                 hold_ratio, seed, strict_amount, trust_replay_actions)
                for path in todo
            ]
            completed = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=build_workers) as executor:
                for cache_path, records_seen, shard_examples in executor.map(
                        _build_episode_cache, jobs):
                    load_built_shard(cache_path)
                    completed += 1
                    if progress_every and stats.records_seen % progress_every == 0:
                        print(
                            f"[build] shards={completed}/{len(todo)} "
                            f"last_records={records_seen} last_examples={shard_examples} "
                            f"records={stats.records_seen} examples={len(examples)} "
                            f"launches={stats.launches} elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )
        else:
            for i, path in enumerate(todo, start=1):
                part_examples, part_stats = _file_to_examples(
                    path, agent_filter, winning_only, hold_ratio, seed, strict_amount,
                    trust_replay_actions=trust_replay_actions)
                if use_cache:
                    _save_cache(cache_of[path], part_examples, part_stats, complete=True)
                examples.extend(part_examples)
                _merge_stats(stats, part_stats)
                if progress_every and stats.records_seen % progress_every == 0:
                    print(f"[build] shards={i}/{len(todo)} records={stats.records_seen} "
                          f"examples={len(examples)} launches={stats.launches} "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)

    if use_cache:
        print(f"[cache] ready: shards={len(paths)} records={stats.records_seen} "
              f"examples={len(examples)} -> {cache_dir}", flush=True)
    return examples, stats, agent_filter, winning_only


def prepare_cached_dataset(folder, agent="winning", min_teacher_games=2, exclude=(),
                           hold_ratio=0.25, seed=0, strict_amount=False,
                           rebuild_cache=False, build_workers=1,
                           progress_every=5000, trust_replay_actions=False,
                           cache_dir=None, cache_readonly=False):
    """Ensure per-episode shards exist, then summarize them without retaining
    examples. Training/eval can stream the returned `cache_paths` shard-by-shard."""
    folders = _resolve_episode_folders(folder)
    agent_filter, winning_only = _agent_filter(folders, agent, min_teacher_games, exclude)
    paths = _episode_paths(folders)
    signature = _cache_signature(
        agent, agent_filter, winning_only, hold_ratio, seed, strict_amount,
        trust_replay_actions)
    cache_dir = _resolve_bc_cache_dir(cache_dir, signature)
    cache_of = {path: _episode_cache_path(cache_dir, path) for path in paths}
    legacy_cache_of = {path: _legacy_episode_cache_path(cache_dir, path) for path in paths}
    todo = []
    t0 = time.time()

    for path in paths:
        cache_path = cache_of[path]
        if rebuild_cache:
            todo.append(path)
            continue
        if os.path.exists(cache_path):
            meta = _load_cache_meta(cache_path)
            if meta is None or not meta.get("complete", True):
                todo.append(path)
            continue
        payload = _load_episode_cache(cache_path, legacy_cache_of[path])
        if payload is None or not payload.get("complete", True):
            todo.append(path)

    print(f"[cache] found {len(paths) - len(todo)}/{len(paths)} episode shards "
          f"under {cache_dir} in {time.time() - t0:.1f}s", flush=True)

    if todo:
        if cache_readonly:
            _readonly_cache_miss(cache_dir, todo)
        print(f"[cache] building {len(todo)} episode shard(s)", flush=True)
        if build_workers > 1 and len(todo) > 1:
            jobs = [
                (path, cache_of[path], agent_filter, winning_only,
                 hold_ratio, seed, strict_amount, trust_replay_actions)
                for path in todo
            ]
            completed = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=build_workers) as executor:
                for _cache_path, records_seen, shard_examples in executor.map(
                        _build_episode_cache, jobs):
                    completed += 1
                    if progress_every and completed % max(1, progress_every) == 0:
                        print(
                            f"[build] shards={completed}/{len(todo)} "
                            f"last_records={records_seen} last_examples={shard_examples} "
                            f"elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )
        else:
            for i, path in enumerate(todo, start=1):
                part_examples, part_stats = _file_to_examples(
                    path, agent_filter, winning_only, hold_ratio, seed, strict_amount,
                    trust_replay_actions=trust_replay_actions)
                _save_cache(cache_of[path], part_examples, part_stats, complete=True)
                if progress_every and i % max(1, progress_every) == 0:
                    print(f"[build] shards={i}/{len(todo)} "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)

    stats = BuildStats()
    episodes = set()
    cache_paths = [cache_of[path] for path in paths]
    for cache_path in cache_paths:
        meta = _load_cache_meta(cache_path)
        if meta is None or not meta.get("complete", True):
            raise SystemExit(f"incomplete BC cache shard: {cache_path}")
        _merge_stats(stats, meta["stats"])
        episodes.update(meta["episodes"])

    print(f"[cache] ready: shards={len(cache_paths)} records={stats.records_seen} "
          f"examples={stats.examples} -> {cache_dir}", flush=True)
    return CachedDataset(cache_dir, cache_paths, stats, agent_filter,
                         winning_only, episodes)


def prepare_cached_dataset_from_cache(cache_dir=None, agent="winning"):
    """Summarize existing BC shards without replay JSON folders.

    This is for read-only Kaggle datasets where the expensive replay inversion has
    already been materialized as per-episode .npz shards.
    """
    cache_dir = _resolve_existing_cache_dir(cache_dir)
    cache_paths = _cache_paths_in_dir(cache_dir)
    if not cache_paths:
        raise SystemExit(f"no BC cache shards found under {cache_dir}")

    stats = BuildStats()
    episodes = set()
    t0 = time.time()
    for cache_path in cache_paths:
        meta = _load_cache_meta(cache_path)
        if meta is None or not meta.get("complete", True):
            raise SystemExit(f"incomplete BC cache shard: {cache_path}")
        _merge_stats(stats, meta["stats"])
        episodes.update(meta["episodes"])
    if not episodes:
        raise SystemExit(f"BC cache under {cache_dir} has no episodes")

    selected_agent = None if agent in ("winning", "all") else agent
    winning_only = agent == "winning"
    print(f"[cache] from-cache shards={len(cache_paths)} records={stats.records_seen} "
          f"examples={stats.examples} episodes={len(episodes)} "
          f"under {cache_dir} in {time.time() - t0:.1f}s", flush=True)
    return CachedDataset(cache_dir, cache_paths, stats, selected_agent,
                         winning_only, episodes)


def split_by_episode(examples, test_frac=0.25, seed=0):
    groups = sorted({ex.episode for ex in examples})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_frac))) if len(groups) > 1 else 0
    test_groups = set(groups[:n_test])
    train = [ex for ex in examples if ex.episode not in test_groups]
    test = [ex for ex in examples if ex.episode in test_groups]
    if not train or not test:
        raise SystemExit("BC split is empty -- add more games or reduce --test-frac")
    return train, test


def split_episode_groups(groups, test_frac=0.25, seed=0):
    groups = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_frac))) if len(groups) > 1 else 0
    test_groups = set(groups[:n_test])
    train_groups = set(groups[n_test:])
    if not train_groups or not test_groups:
        raise SystemExit("BC split is empty -- add more games or reduce --test-frac")
    return train_groups, test_groups


class BCPolicy(nn.Module):
    """Small entity policy for STOP/source/target/amount imitation."""

    def __init__(self, hidden=128, source_edges=False,
                 planet_attn=False, planet_attn_heads=4, target_inbound=False):
        super().__init__()
        self.hidden = hidden
        self.planet_attn = planet_attn
        self.planet_attn_heads = planet_attn_heads
        # Opt-in relational source head: pool each candidate source's outgoing
        # edges into the source pre-activation. Default off keeps BCPolicy,
        # ActorCritic, and existing saved checkpoints byte-identical.
        self.source_edges = source_edges
        # Opt-in target-head in-turn focus: feed per-target committed-inbound this
        # turn into the target pre-activation (mirrors source_committed). Default
        # off keeps every saved checkpoint byte-identical.
        self.target_inbound = target_inbound
        self.planet = nn.Sequential(
            nn.Linear(contract.DP, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        if planet_attn:
            if hidden % planet_attn_heads != 0:
                raise ValueError(
                    f"hidden={hidden} must be divisible by "
                    f"planet_attn_heads={planet_attn_heads}")
            self.planet_attn_layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=planet_attn_heads,
                dim_feedforward=hidden * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
        else:
            self.planet_attn_layer = None
        self.fleet = nn.Sequential(
            nn.Linear(contract.DF, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.glob = nn.Sequential(nn.Linear(contract.DG, hidden), nn.ReLU())
        self.edge = nn.Sequential(nn.Linear(contract.DE, hidden), nn.ReLU())
        self.ctx = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU())
        # autoregressive per-step memory: scalars -> stop head, per-planet
        # committed fraction -> source head.
        self.step_proj = nn.Linear(2, hidden)
        self.stop = nn.Linear(hidden * 2, 1)
        self.source_committed = nn.Linear(1, hidden)
        self.source_ctx = nn.Linear(hidden, hidden)
        # masked mean+max pooled outgoing-edge summary -> source pre-activation
        self.source_edge = nn.Linear(hidden * 2, hidden) if source_edges else None
        self.source_score = nn.Linear(hidden, 1)
        self.target_ctx = nn.Linear(hidden, hidden)
        self.target_src = nn.Linear(hidden, hidden)
        self.target_inbound_proj = nn.Linear(1, hidden) if target_inbound else None
        self.target_score = nn.Linear(hidden, 1)
        self.amount = nn.Sequential(
            nn.Linear(hidden * 4 + contract.DE, hidden), nn.ReLU(),
            nn.Linear(hidden, config.N_AMOUNT_BUCKETS),
        )

    @staticmethod
    def _masked_mean(x, mask):
        mask_f = mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        return (x * mask_f).sum(dim=1) / denom

    def encode(self, batch):
        p = self.planet(batch["planets"])
        if self.planet_attn_layer is not None:
            p = self.planet_attn_layer(
                p, src_key_padding_mask=~batch["planet_mask"])
            p = p * batch["planet_mask"].float().unsqueeze(-1)
        f = self.fleet(batch["fleets"])
        p_pool = self._masked_mean(p, batch["planet_mask"])
        f_pool = self._masked_mean(f, batch["fleet_mask"])
        g = self.glob(batch["glob"])
        ctx = self.ctx(torch.cat([p_pool, f_pool, g], dim=-1))
        return p, ctx

    def stop_logits(self, ctx, step_scalars):
        step_h = torch.tanh(self.step_proj(step_scalars))
        return self.stop(torch.cat([ctx, step_h], dim=-1)).squeeze(-1)

    def source_logits(self, planet_h, ctx, committed, edges=None, planet_mask=None,
                      edge_h=None, source_edge_summary=None):
        c = self.source_committed(committed.unsqueeze(-1))
        h = planet_h + c + self.source_ctx(ctx).unsqueeze(1)
        if self.source_edges and edges is not None:
            if source_edge_summary is None:
                source_edge_summary = self._source_edge_summary(
                    edges, planet_mask, edge_h=edge_h)
            h = h + source_edge_summary
        return self.source_score(torch.tanh(h)).squeeze(-1)

    def _source_edge_summary(self, edges, planet_mask, edge_h=None):
        """Per candidate source planet, pool its outgoing edges (row `src` of the
        [B, P(src), P(tgt), DE] edge matrix) over valid target rows -> [B, P, hidden].
        Masked mean (average reachability) + masked max (best single option) reuse
        the shared edge encoder; the relational signal the mean-pool ctx drops."""
        if edge_h is None:
            edge_h = self.edge(edges)                          # [B, P, P, hidden]
        if planet_mask is None:
            tmask = torch.ones(edge_h.shape[:3], device=edge_h.device).unsqueeze(-1)
        else:
            tmask = planet_mask.float().unsqueeze(1).unsqueeze(-1)   # [B, 1, P, 1]
        denom = tmask.sum(dim=2).clamp_min(1.0)                # [B, P, 1]
        edge_mean = (edge_h * tmask).sum(dim=2) / denom        # [B, P, hidden]
        edge_max = edge_h.masked_fill(tmask == 0, -1e9).max(dim=2).values
        return self.source_edge(torch.cat([edge_mean, edge_max], dim=-1))

    def target_logits(self, planet_h, ctx, edges, source_idx, inbound=None,
                      edge_h=None):
        batch_idx = torch.arange(planet_h.size(0), device=planet_h.device)
        src_h = planet_h[batch_idx, source_idx]
        src_edge_h = (edge_h[batch_idx, source_idx] if edge_h is not None
                      else self.edge(edges[batch_idx, source_idx]))
        h = (planet_h + src_edge_h + self.target_ctx(ctx).unsqueeze(1)
             + self.target_src(src_h).unsqueeze(1))
        if self.target_inbound and inbound is not None:
            h = h + self.target_inbound_proj(inbound.unsqueeze(-1))
        return self.target_score(torch.tanh(h)).squeeze(-1)

    def amount_logits(self, planet_h, ctx, edges, source_idx, target_idx,
                      edge_h=None):
        batch_idx = torch.arange(planet_h.size(0), device=planet_h.device)
        src_h = planet_h[batch_idx, source_idx]
        tgt_h = planet_h[batch_idx, target_idx]
        edge_raw = edges[batch_idx, source_idx, target_idx]
        pair_edge_h = (edge_h[batch_idx, source_idx, target_idx]
                       if edge_h is not None else self.edge(edge_raw))
        return self.amount(torch.cat([ctx, src_h, tgt_h, pair_edge_h, edge_raw], dim=-1))


def _tensor_batch(examples: Iterable[BCExample], device):
    examples = list(examples)
    return {
        "planets": torch.tensor(np.stack([e.planets for e in examples]), device=device),
        "planet_mask": torch.tensor(np.stack([e.planet_mask for e in examples]), device=device),
        "fleets": torch.tensor(np.stack([e.fleets for e in examples]), device=device),
        "fleet_mask": torch.tensor(np.stack([e.fleet_mask for e in examples]), device=device),
        "glob": torch.tensor(np.stack([e.glob for e in examples]), device=device),
        "edges": torch.tensor(np.stack([e.edges for e in examples]), device=device),
    }


def _tensor_packed_features(batch_np, device):
    return {
        "planets": torch.as_tensor(batch_np["planets"], device=device),
        "planet_mask": torch.as_tensor(batch_np["planet_mask"], device=device),
        "fleets": torch.as_tensor(batch_np["fleets"], device=device),
        "fleet_mask": torch.as_tensor(batch_np["fleet_mask"], device=device),
        "glob": torch.as_tensor(batch_np["glob"], device=device),
        "edges": torch.as_tensor(batch_np["edges"], device=device),
    }


def _masked_cross_entropy(logits, labels, mask):
    masked = logits.masked_fill(~mask, -1e9)
    return F.cross_entropy(masked, labels)


# Stop-head class rebalance. The decision stream is dominated by stop=1 (every
# turn ends with a stop; every hold turn is a pure stop=1), so plain BCE collapses
# the stop head to "always stop" (P(stop)->1, never launching). pos_weight<1
# down-weights the stop=1 term so the minority launch (stop=0) decisions count,
# letting the head learn WHEN to fire. 1.0 == original behavior. Set per run from
# --stop-pos-weight (a run-global hyperparameter, hence module scope).
_STOP_POS_WEIGHT = 1.0


def _stop_bce(logits, stop_y):
    """BCE for the stop head with the run's stop-class rebalance (pos_weight)."""
    if _STOP_POS_WEIGHT == 1.0:
        return F.binary_cross_entropy_with_logits(logits, stop_y)
    pw = torch.as_tensor(_STOP_POS_WEIGHT, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, stop_y, pos_weight=pw)


def _train_batch(model, batch_examples, optimizer, device):
    batch = _tensor_batch(batch_examples, device)
    planet_h, ctx = model.encode(batch)
    loss = torch.zeros((), device=device)
    decisions = 0
    max_steps = max(len(ex.labels) for ex in batch_examples)
    for step in range(max_steps):
        idxs = [i for i, ex in enumerate(batch_examples) if step < len(ex.labels)]
        if not idxs:
            continue
        idx_t = torch.tensor(idxs, device=device)
        labels = [batch_examples[i].labels[step] for i in idxs]
        stop_y = torch.tensor([d.stop for d in labels], dtype=torch.float32, device=device)
        stop_state = torch.tensor(
            np.stack([d.step_scalars for d in labels]), device=device)
        loss = loss + _stop_bce(
            model.stop_logits(ctx[idx_t], stop_state), stop_y)
        decisions += len(labels)

        launch_positions = [j for j, d in enumerate(labels) if d.stop == 0]
        if not launch_positions:
            continue
        li = torch.tensor([idxs[j] for j in launch_positions], device=device)
        launch = [labels[j] for j in launch_positions]
        src_y = torch.tensor([d.source for d in launch], device=device)
        tgt_y = torch.tensor([d.target for d in launch], device=device)
        amt_y = torch.tensor([d.amount for d in launch], device=device)
        src_mask = torch.tensor(np.stack([d.source_mask for d in launch]), device=device)
        tgt_mask = torch.tensor(np.stack([d.target_mask for d in launch]), device=device)
        amt_mask = torch.tensor(np.stack([d.amount_mask for d in launch]), device=device)
        src_committed = torch.tensor(
            np.stack([d.step_committed for d in launch]), device=device)
        tgt_inbound = torch.tensor(
            np.stack([d.step_inbound for d in launch]), device=device)

        src_logits = model.source_logits(
            planet_h[li], ctx[li], src_committed,
            batch["edges"][li], batch["planet_mask"][li])
        loss = loss + _masked_cross_entropy(src_logits, src_y, src_mask)
        tgt_logits = model.target_logits(
            planet_h[li], ctx[li], batch["edges"][li], src_y, tgt_inbound)
        loss = loss + _masked_cross_entropy(tgt_logits, tgt_y, tgt_mask)
        amt_logits = model.amount_logits(
            planet_h[li], ctx[li], batch["edges"][li], src_y, tgt_y)
        loss = loss + _masked_cross_entropy(amt_logits, amt_y, amt_mask)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach().cpu()), max(1, decisions)


def train_epoch(model, examples, optimizer, device, batch_size, seed):
    model.train()
    rng = random.Random(seed)
    order = list(examples)
    rng.shuffle(order)
    total_loss = total_decisions = 0
    for start in range(0, len(order), batch_size):
        batch_examples = order[start:start + batch_size]
        loss, decisions = _train_batch(model, batch_examples, optimizer, device)
        total_loss += loss
        total_decisions += decisions
    return total_loss / max(1, total_decisions)


def _packed_rows(data, idxs):
    out = {}
    for key in _PACKED_ARRAY_KEYS:
        if isinstance(data, dict):
            out[key] = np.asarray(data[key][idxs])
        elif key in data.files:
            out[key] = np.asarray(data[key][idxs])
        elif key == "step_inbound":
            label_valid = np.asarray(data["label_valid"][idxs])
            out[key] = np.zeros(label_valid.shape + (config.P_MAX,), dtype=np.float32)
        else:
            raise KeyError(f"{key} is not a file in the archive")
    return out


def _slice_packed_rows(chunk, start, stop):
    return {key: value[start:stop] for key, value in chunk.items()}


def _concat_packed_batches(chunks):
    if len(chunks) == 1:
        return chunks[0]
    max_steps = max(
        int(chunk["label_valid"].shape[1])
        for chunk in chunks
        if chunk["label_valid"].ndim >= 2
    )
    out = {}
    for key in _PACKED_ARRAY_KEYS:
        arrays = [chunk[key] for chunk in chunks]
        if key in _PACKED_STEP_KEYS:
            arrays = [_pad_packed_steps(key, arr, max_steps) for arr in arrays]
        out[key] = np.concatenate(arrays, axis=0)
    return out


def _pad_packed_steps(key, arr, max_steps):
    if arr.shape[1] == max_steps:
        return arr
    shape = (arr.shape[0], max_steps) + arr.shape[2:]
    fill = _PACKED_PAD_VALUES.get(key, 0)
    padded = np.full(shape, fill, dtype=arr.dtype)
    padded[:, :arr.shape[1], ...] = arr
    return padded


def _iter_packed_cached_batches(cache_paths, groups, batch_size, seed=None, shuffle=True):
    paths = list(cache_paths)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(paths)
    pending = []
    pending_count = 0
    for cache_path in paths:
        with np.load(cache_path, allow_pickle=False) as data:
            idxs = [i for i, episode in enumerate(data["episodes"]) if str(episode) in groups]
            if shuffle:
                rng.shuffle(idxs)
            for start in range(0, len(idxs), batch_size):
                chunk = _packed_rows(data, idxs[start:start + batch_size])
                offset = 0
                n = int(chunk["planets"].shape[0])
                while offset < n:
                    take = min(batch_size - pending_count, n - offset)
                    pending.append(_slice_packed_rows(chunk, offset, offset + take))
                    pending_count += take
                    offset += take
                    if pending_count == batch_size:
                        yield _concat_packed_batches(pending)
                        pending = []
                        pending_count = 0
    if pending:
        yield _concat_packed_batches(pending)


def _load_packed_cache_rows(cache_path, groups):
    with np.load(cache_path, allow_pickle=False) as data:
        idxs = [i for i, episode in enumerate(data["episodes"]) if str(episode) in groups]
        if not idxs:
            return None
        return _packed_rows(data, idxs)


def preload_packed_cache(cache_paths, groups, label):
    chunks = []
    total_rows = 0
    total_bytes = 0
    t0 = time.time()
    for i, cache_path in enumerate(cache_paths, start=1):
        chunk = _load_packed_cache_rows(cache_path, groups)
        if chunk is None:
            continue
        chunks.append(chunk)
        total_rows += int(chunk["planets"].shape[0])
        total_bytes += sum(arr.nbytes for arr in chunk.values())
        if i % 100 == 0:
            print(
                f"[cache] preloaded {label} shards={i}/{len(cache_paths)} "
                f"rows={total_rows} mem={total_bytes / (1024 ** 3):.1f}GiB "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
    print(
        f"[cache] preloaded {label}: chunks={len(chunks)} rows={total_rows} "
        f"mem={total_bytes / (1024 ** 3):.1f}GiB "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return chunks


def _iter_preloaded_packed_batches(chunks, batch_size, seed=None, shuffle=True):
    order = list(chunks)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    pending = []
    pending_count = 0
    for source in order:
        n = int(source["planets"].shape[0])
        idxs = list(range(n))
        if shuffle:
            rng.shuffle(idxs)
        for start in range(0, n, batch_size):
            chunk = _packed_rows(source, idxs[start:start + batch_size])
            offset = 0
            chunk_n = int(chunk["planets"].shape[0])
            while offset < chunk_n:
                take = min(batch_size - pending_count, chunk_n - offset)
                pending.append(_slice_packed_rows(chunk, offset, offset + take))
                pending_count += take
                offset += take
                if pending_count == batch_size:
                    yield _concat_packed_batches(pending)
                    pending = []
                    pending_count = 0
    if pending:
        yield _concat_packed_batches(pending)


def _train_packed_batch(model, batch_np, optimizer, device):
    batch = _tensor_packed_features(batch_np, device)
    planet_h, ctx = model.encode(batch)
    label_valid = torch.as_tensor(batch_np["label_valid"], device=device)
    stop = torch.as_tensor(batch_np["stop"], device=device)
    source = torch.as_tensor(batch_np["source"], dtype=torch.long, device=device)
    target = torch.as_tensor(batch_np["target"], dtype=torch.long, device=device)
    amount = torch.as_tensor(batch_np["amount"], dtype=torch.long, device=device)
    source_mask = torch.as_tensor(batch_np["source_mask"], device=device)
    target_mask = torch.as_tensor(batch_np["target_mask"], device=device)
    amount_mask = torch.as_tensor(batch_np["amount_mask"], device=device)
    step_committed = torch.as_tensor(batch_np["step_committed"], device=device)
    step_inbound = torch.as_tensor(batch_np["step_inbound"], device=device)
    step_scalars = torch.as_tensor(batch_np["step_scalars"], device=device)

    loss = torch.zeros((), device=device)
    decisions = 0
    for step in range(label_valid.shape[1]):
        valid = label_valid[:, step]
        if not bool(valid.any()):
            continue
        idx_t = valid.nonzero(as_tuple=False).squeeze(1)
        stop_y = stop[idx_t, step].float()
        loss = loss + _stop_bce(
            model.stop_logits(ctx[idx_t], step_scalars[idx_t, step]), stop_y)
        decisions += int(idx_t.numel())

        launch = valid & (stop[:, step] == 0)
        if not bool(launch.any()):
            continue
        li = launch.nonzero(as_tuple=False).squeeze(1)
        src_y = source[li, step]
        tgt_y = target[li, step]
        amt_y = amount[li, step]
        src_logits = model.source_logits(
            planet_h[li], ctx[li], step_committed[li, step],
            batch["edges"][li], batch["planet_mask"][li])
        loss = loss + _masked_cross_entropy(src_logits, src_y, source_mask[li, step])
        tgt_logits = model.target_logits(
            planet_h[li], ctx[li], batch["edges"][li], src_y, step_inbound[li, step])
        loss = loss + _masked_cross_entropy(tgt_logits, tgt_y, target_mask[li, step])
        amt_logits = model.amount_logits(
            planet_h[li], ctx[li], batch["edges"][li], src_y, tgt_y)
        loss = loss + _masked_cross_entropy(amt_logits, amt_y, amount_mask[li, step])

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach().cpu()), max(1, decisions)


def train_epoch_cached_packed(model, cache_paths, train_groups, optimizer, device,
                              batch_size, seed):
    model.train()
    total_loss = total_decisions = 0
    for batch_np in _iter_packed_cached_batches(
            cache_paths, train_groups, batch_size, seed=seed, shuffle=True):
        loss, decisions = _train_packed_batch(model, batch_np, optimizer, device)
        total_loss += loss
        total_decisions += decisions
    return total_loss / max(1, total_decisions)


def train_epoch_preloaded_packed(model, chunks, optimizer, device, batch_size, seed):
    model.train()
    total_loss = total_decisions = 0
    for batch_np in _iter_preloaded_packed_batches(
            chunks, batch_size, seed=seed, shuffle=True):
        loss, decisions = _train_packed_batch(model, batch_np, optimizer, device)
        total_loss += loss
        total_decisions += decisions
    return total_loss / max(1, total_decisions)


def _iter_cached_batches(cache_paths, groups, batch_size, seed=None, shuffle=True):
    paths = list(cache_paths)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(paths)
    batch = []
    for cache_path in paths:
        payload = _load_cache(cache_path)
        shard = [ex for ex in payload["examples"] if ex.episode in groups]
        if shuffle:
            rng.shuffle(shard)
        for ex in shard:
            batch.append(ex)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def train_epoch_cached(model, cache_paths, train_groups, optimizer, device,
                       batch_size, seed):
    model.train()
    total_loss = total_decisions = 0
    for batch_examples in _iter_cached_batches(
            cache_paths, train_groups, batch_size, seed=seed, shuffle=True):
        loss, decisions = _train_batch(model, batch_examples, optimizer, device)
        total_loss += loss
        total_decisions += decisions
    return total_loss / max(1, total_decisions)


def _new_eval_stats():
    return {
        "stop_correct": 0, "stop_total": 0,
        "source_correct": 0, "target_correct": 0, "amount_correct": 0,
        "source_top3_correct": 0, "source_top5_correct": 0,
        "launch_exact": 0, "launch_total": 0,
        "stop_probs": [], "stop_labels": [], "stop_contexts": [], "stop_steps": [],
        "phase": {
            ph: {
                "source_correct": 0, "source_top3_correct": 0,
                "target_correct": 0, "launch_total": 0,
            }
            for ph in phase.PHASES
        },
        "source_by_step": {
            str(k): {"correct": 0, "top3_correct": 0, "total": 0}
            for k in range(config.K_MAX_LAUNCHES)
        },
        "source_legal_bins": {
            key: {"correct": 0, "top3_correct": 0, "total": 0}
            for key in ("1", "2", "3-4", "5-8", "9+")
        },
        "src_ok": {"target_correct": 0, "amount_correct": 0, "total": 0},
        "src_bad": {"target_correct": 0, "amount_correct": 0, "total": 0},
    }


def _eval_batch(model, batch_examples, device, stats):
    batch = _tensor_batch(batch_examples, device)
    planet_h, ctx = model.encode(batch)
    max_steps = max(len(ex.labels) for ex in batch_examples)
    for step in range(max_steps):
        idxs = [i for i, ex in enumerate(batch_examples) if step < len(ex.labels)]
        idx_t = torch.tensor(idxs, device=device)
        labels = [batch_examples[i].labels[step] for i in idxs]
        stop_state = torch.tensor(
            np.stack([d.step_scalars for d in labels]), device=device)
        stop_probs = torch.sigmoid(
            model.stop_logits(ctx[idx_t], stop_state)).cpu().numpy()
        stop_pred = stop_probs >= 0.5
        for pred, prob, d in zip(stop_pred, stop_probs, labels):
            stats["stop_correct"] += int(int(pred) == d.stop)
            stats["stop_total"] += 1
            step_idx = int(round(float(d.step_scalars[0]) * config.K_MAX_LAUNCHES))
            step_idx = max(0, min(config.K_MAX_LAUNCHES, step_idx))
            stats["stop_probs"].append(float(prob))
            stats["stop_labels"].append(int(d.stop))
            stats["stop_contexts"].append(_stop_context(step_idx, int(d.stop)))
            stats["stop_steps"].append(step_idx)

        for local_i, d in zip(idxs, labels):
            if d.stop:
                continue
            one = torch.tensor([local_i], device=device)
            src_mask = torch.tensor(d.source_mask[None, :], device=device)
            tgt_mask = torch.tensor(d.target_mask[None, :], device=device)
            amt_mask = torch.tensor(d.amount_mask[None, :], device=device)
            src_committed = torch.tensor(d.step_committed[None, :], device=device)
            tgt_inbound = torch.tensor(d.step_inbound[None, :], device=device)
            legal_sources = int(d.source_mask.sum())
            src_logits = model.source_logits(
                planet_h[one], ctx[one], src_committed,
                batch["edges"][one], batch["planet_mask"][one])
            masked_src_logits = src_logits.masked_fill(~src_mask, -1e9)
            src_pred = int(masked_src_logits.argmax(dim=-1).item())
            top3_k = min(3, legal_sources)
            top5_k = min(5, legal_sources)
            src_top3 = bool(top3_k and (
                masked_src_logits.topk(top3_k, dim=-1).indices == d.source).any())
            src_top5 = bool(top5_k and (
                masked_src_logits.topk(top5_k, dim=-1).indices == d.source).any())
            tgt_logits = model.target_logits(
                planet_h[one], ctx[one], batch["edges"][one],
                torch.tensor([d.source], device=device), tgt_inbound)
            tgt_pred = int(tgt_logits.masked_fill(
                ~tgt_mask, -1e9).argmax(dim=-1).item())
            amt_logits = model.amount_logits(
                planet_h[one], ctx[one], batch["edges"][one],
                torch.tensor([d.source], device=device),
                torch.tensor([d.target], device=device))
            amt_pred = int(amt_logits.masked_fill(~amt_mask, -1e9).argmax(dim=-1).item())
            src_ok = src_pred == d.source
            tgt_ok = tgt_pred == d.target
            amt_ok = amt_pred == d.amount
            stats["source_correct"] += int(src_ok)
            stats["source_top3_correct"] += int(src_top3)
            stats["source_top5_correct"] += int(src_top5)
            stats["target_correct"] += int(tgt_ok)
            stats["amount_correct"] += int(amt_ok)
            stats["launch_exact"] += int(src_ok and tgt_ok and amt_ok)
            stats["launch_total"] += 1
            step_idx = int(round(float(d.step_scalars[0]) * config.K_MAX_LAUNCHES))
            step_idx = max(0, min(config.K_MAX_LAUNCHES - 1, step_idx))
            step_row = stats["source_by_step"][str(step_idx)]
            step_row["correct"] += int(src_ok)
            step_row["top3_correct"] += int(src_top3)
            step_row["total"] += 1
            if legal_sources <= 1:
                legal_bin = "1"
            elif legal_sources == 2:
                legal_bin = "2"
            elif legal_sources <= 4:
                legal_bin = "3-4"
            elif legal_sources <= 8:
                legal_bin = "5-8"
            else:
                legal_bin = "9+"
            legal_row = stats["source_legal_bins"][legal_bin]
            legal_row["correct"] += int(src_ok)
            legal_row["top3_correct"] += int(src_top3)
            legal_row["total"] += 1
            cond = stats["src_ok" if src_ok else "src_bad"]
            cond["target_correct"] += int(tgt_ok)
            cond["amount_correct"] += int(amt_ok)
            cond["total"] += 1
            ph = batch_examples[local_i].phase
            if ph in stats["phase"]:
                stats["phase"][ph]["source_correct"] += int(src_ok)
                stats["phase"][ph]["source_top3_correct"] += int(src_top3)
                stats["phase"][ph]["target_correct"] += int(tgt_ok)
                stats["phase"][ph]["launch_total"] += 1


def _eval_packed_batch(model, batch_np, device, stats):
    batch = _tensor_packed_features(batch_np, device)
    planet_h, ctx = model.encode(batch)
    label_valid_np = batch_np["label_valid"]
    stop_np = batch_np["stop"]
    source_np = batch_np["source"]
    target_np = batch_np["target"]
    amount_np = batch_np["amount"]
    source_mask_np = batch_np["source_mask"]
    step_scalars_np = batch_np["step_scalars"]

    label_valid = torch.as_tensor(label_valid_np, device=device)
    source = torch.as_tensor(source_np, dtype=torch.long, device=device)
    target = torch.as_tensor(target_np, dtype=torch.long, device=device)
    amount = torch.as_tensor(amount_np, dtype=torch.long, device=device)
    source_mask = torch.as_tensor(source_mask_np, device=device)
    target_mask = torch.as_tensor(batch_np["target_mask"], device=device)
    amount_mask = torch.as_tensor(batch_np["amount_mask"], device=device)
    step_committed = torch.as_tensor(batch_np["step_committed"], device=device)
    step_inbound = torch.as_tensor(batch_np["step_inbound"], device=device)
    step_scalars = torch.as_tensor(step_scalars_np, device=device)

    for step in range(label_valid_np.shape[1]):
        valid_rows = np.flatnonzero(label_valid_np[:, step])
        if valid_rows.size == 0:
            continue
        idx_t = torch.as_tensor(valid_rows, dtype=torch.long, device=device)
        stop_probs = torch.sigmoid(
            model.stop_logits(ctx[idx_t], step_scalars[idx_t, step])
        ).cpu().numpy()
        stop_labels = stop_np[valid_rows, step].astype(np.int32, copy=False)
        stop_pred = stop_probs >= 0.5
        for row, pred, prob, stop_label in zip(valid_rows, stop_pred, stop_probs, stop_labels):
            stats["stop_correct"] += int(int(pred) == int(stop_label))
            stats["stop_total"] += 1
            step_idx = int(round(float(step_scalars_np[row, step, 0]) * config.K_MAX_LAUNCHES))
            step_idx = max(0, min(config.K_MAX_LAUNCHES, step_idx))
            stats["stop_probs"].append(float(prob))
            stats["stop_labels"].append(int(stop_label))
            stats["stop_contexts"].append(_stop_context(step_idx, int(stop_label)))
            stats["stop_steps"].append(step_idx)

        launch_rows = valid_rows[stop_labels == 0]
        if launch_rows.size == 0:
            continue
        li = torch.as_tensor(launch_rows, dtype=torch.long, device=device)
        src_y = source[li, step]
        tgt_y = target[li, step]
        amt_y = amount[li, step]
        src_logits = model.source_logits(
            planet_h[li], ctx[li], step_committed[li, step],
            batch["edges"][li], batch["planet_mask"][li])
        masked_src_logits = src_logits.masked_fill(~source_mask[li, step], -1e9)
        src_pred = masked_src_logits.argmax(dim=-1).cpu().numpy()
        src_top = masked_src_logits.topk(
            min(5, masked_src_logits.shape[-1]), dim=-1).indices.cpu().numpy()
        tgt_logits = model.target_logits(
            planet_h[li], ctx[li], batch["edges"][li], src_y, step_inbound[li, step])
        tgt_pred = tgt_logits.masked_fill(
            ~target_mask[li, step], -1e9).argmax(dim=-1).cpu().numpy()
        amt_logits = model.amount_logits(
            planet_h[li], ctx[li], batch["edges"][li], src_y, tgt_y)
        amt_pred = amt_logits.masked_fill(
            ~amount_mask[li, step], -1e9).argmax(dim=-1).cpu().numpy()

        for j, row in enumerate(launch_rows):
            true_src = int(source_np[row, step])
            true_tgt = int(target_np[row, step])
            true_amt = int(amount_np[row, step])
            legal_sources = int(source_mask_np[row, step].sum())
            top3_k = min(3, legal_sources)
            top5_k = min(5, legal_sources)
            src_ok = int(src_pred[j]) == true_src
            src_top3 = bool(top3_k and true_src in src_top[j, :top3_k])
            src_top5 = bool(top5_k and true_src in src_top[j, :top5_k])
            tgt_ok = int(tgt_pred[j]) == true_tgt
            amt_ok = int(amt_pred[j]) == true_amt
            stats["source_correct"] += int(src_ok)
            stats["source_top3_correct"] += int(src_top3)
            stats["source_top5_correct"] += int(src_top5)
            stats["target_correct"] += int(tgt_ok)
            stats["amount_correct"] += int(amt_ok)
            stats["launch_exact"] += int(src_ok and tgt_ok and amt_ok)
            stats["launch_total"] += 1
            step_idx = int(round(float(step_scalars_np[row, step, 0]) * config.K_MAX_LAUNCHES))
            step_idx = max(0, min(config.K_MAX_LAUNCHES - 1, step_idx))
            step_row = stats["source_by_step"][str(step_idx)]
            step_row["correct"] += int(src_ok)
            step_row["top3_correct"] += int(src_top3)
            step_row["total"] += 1
            if legal_sources <= 1:
                legal_bin = "1"
            elif legal_sources == 2:
                legal_bin = "2"
            elif legal_sources <= 4:
                legal_bin = "3-4"
            elif legal_sources <= 8:
                legal_bin = "5-8"
            else:
                legal_bin = "9+"
            legal_row = stats["source_legal_bins"][legal_bin]
            legal_row["correct"] += int(src_ok)
            legal_row["top3_correct"] += int(src_top3)
            legal_row["total"] += 1
            cond = stats["src_ok" if src_ok else "src_bad"]
            cond["target_correct"] += int(tgt_ok)
            cond["amount_correct"] += int(amt_ok)
            cond["total"] += 1
            ph = str(batch_np["phases"][row])
            if ph in stats["phase"]:
                stats["phase"][ph]["source_correct"] += int(src_ok)
                stats["phase"][ph]["source_top3_correct"] += int(src_top3)
                stats["phase"][ph]["target_correct"] += int(tgt_ok)
                stats["phase"][ph]["launch_total"] += 1


def evaluate(model, examples, device, batch_size):
    model.eval()
    stats = _new_eval_stats()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            _eval_batch(model, examples[start:start + batch_size], device, stats)
    return _rates(stats)


def evaluate_cached(model, cache_paths, groups, device, batch_size):
    model.eval()
    stats = _new_eval_stats()
    with torch.no_grad():
        for batch_examples in _iter_cached_batches(
                cache_paths, groups, batch_size, shuffle=False):
            _eval_batch(model, batch_examples, device, stats)
    return _rates(stats)


def evaluate_cached_packed(model, cache_paths, groups, device, batch_size):
    model.eval()
    stats = _new_eval_stats()
    with torch.no_grad():
        for batch_np in _iter_packed_cached_batches(
                cache_paths, groups, batch_size, shuffle=False):
            _eval_packed_batch(model, batch_np, device, stats)
    return _rates(stats)


def evaluate_preloaded_packed(model, chunks, device, batch_size):
    model.eval()
    stats = _new_eval_stats()
    with torch.no_grad():
        for batch_np in _iter_preloaded_packed_batches(
                chunks, batch_size, shuffle=False):
            _eval_packed_batch(model, batch_np, device, stats)
    return _rates(stats)


def count_cached_examples(cache_paths, groups):
    total = 0
    for cache_path in cache_paths:
        total += _count_cache_examples(cache_path, groups)
    return total


def cache_paths_for_groups(cache_paths, groups):
    return [path for path in cache_paths if _count_cache_examples(path, groups) > 0]


def _rate(num, den):
    return num / den if den else float("nan")


def _stop_context(step_idx, stop):
    if step_idx == 0:
        return "hold" if stop else "first_launch"
    return "terminal_stop" if stop else "continue"


def _summary(values):
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
    }


def _best_stop_threshold(probs, labels):
    if not probs:
        return {"threshold": float("nan"), "acc": float("nan")}
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    ordered = sorted(set(float(x) for x in p))
    candidates = [0.0, 1.0, 0.5, 0.9, 0.95, 0.99]
    candidates.extend((a + b) / 2.0 for a, b in zip(ordered, ordered[1:]))
    best_t, best_acc = 0.5, -1.0
    for t in candidates:
        acc = float(((p >= t).astype(np.int32) == y).mean())
        if acc > best_acc:
            best_t, best_acc = t, acc
    return {"threshold": float(best_t), "acc": float(best_acc)}


def _stop_diag(probs, labels, contexts, steps):
    out = {
        "overall": _summary(probs),
        "best_threshold": _best_stop_threshold(probs, labels),
        "by_context": {},
        "by_step": {},
        "threshold_sweep": {},
    }
    for name in ("hold", "first_launch", "continue", "terminal_stop"):
        vals = [p for p, c in zip(probs, contexts) if c == name]
        out["by_context"][name] = _summary(vals)
    for step in range(config.K_MAX_LAUNCHES + 1):
        idx = [i for i, s in enumerate(steps) if s == step]
        if not idx:
            continue
        vals = [probs[i] for i in idx]
        ys = [labels[i] for i in idx]
        row = _summary(vals)
        row["teacher_stop_rate"] = float(np.mean(ys))
        row["acc_at_0.5"] = float(
            np.mean((np.asarray(vals) >= 0.5) == np.asarray(ys, dtype=bool)))
        out["by_step"][str(step)] = row
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    for t in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99):
        pred = (p >= t).astype(np.int32)
        out["threshold_sweep"][f"{t:g}"] = {
            "acc": float((pred == y).mean()) if len(y) else float("nan"),
            "pred_stop_rate": float(pred.mean()) if len(pred) else float("nan"),
        }
    return out


def _stop_launch_recall(stats):
    """Recall on the stop=0 (launch) decisions: of the turns the expert launched,
    how often did the head predict launch (P(stop) < 0.5)? ~0 == collapsed head."""
    labels = np.asarray(stats["stop_labels"])
    probs = np.asarray(stats["stop_probs"])
    if labels.size == 0:
        return float("nan")
    launch = labels == 0
    if not launch.any():
        return float("nan")
    return float((probs[launch] < 0.5).mean())


def _rates(stats):
    launch_total = stats["launch_total"]
    out = {
        "stop_acc": _rate(stats["stop_correct"], stats["stop_total"]),
        "source_acc": _rate(stats["source_correct"], launch_total),
        "source_top3_acc": _rate(stats["source_top3_correct"], launch_total),
        "source_top5_acc": _rate(stats["source_top5_correct"], launch_total),
        "target_acc": _rate(stats["target_correct"], launch_total),
        "amount_acc": _rate(stats["amount_correct"], launch_total),
        "launch_exact": _rate(stats["launch_exact"], launch_total),
        "launch_total": launch_total,
        "stop_total": stats["stop_total"],
        # Collapse watch: stop_acc is dominated by the stop=1 base rate, so an
        # "always stop" head still scores high. launch_recall (recall on the
        # stop=0 launch decisions) and mean_p_stop expose that collapse directly.
        "stop_launch_recall": _stop_launch_recall(stats),
        "mean_p_stop": (float(np.mean(stats["stop_probs"]))
                        if stats["stop_probs"] else float("nan")),
        "phase_target_acc": {},
        "source_diag": {
            "by_step": {},
            "by_phase": {},
            "by_legal_sources": {},
            "conditioned": {},
        },
    }
    if stats.get("stop_probs"):
        out["stop_diag"] = _stop_diag(
            stats["stop_probs"], stats["stop_labels"],
            stats["stop_contexts"], stats["stop_steps"])
    for ph, s in stats["phase"].items():
        out["phase_target_acc"][ph] = _rate(s["target_correct"], s["launch_total"])
        out["source_diag"]["by_phase"][ph] = {
            "source_acc": _rate(s["source_correct"], s["launch_total"]),
            "source_top3_acc": _rate(s["source_top3_correct"], s["launch_total"]),
            "launch_total": s["launch_total"],
        }
    for step, s in stats["source_by_step"].items():
        if not s["total"]:
            continue
        out["source_diag"]["by_step"][step] = {
            "source_acc": _rate(s["correct"], s["total"]),
            "source_top3_acc": _rate(s["top3_correct"], s["total"]),
            "launch_total": s["total"],
        }
    for name, s in stats["source_legal_bins"].items():
        if not s["total"]:
            continue
        out["source_diag"]["by_legal_sources"][name] = {
            "source_acc": _rate(s["correct"], s["total"]),
            "source_top3_acc": _rate(s["top3_correct"], s["total"]),
            "launch_total": s["total"],
        }
    for name in ("src_ok", "src_bad"):
        s = stats[name]
        out["source_diag"]["conditioned"][name] = {
            "target_acc": _rate(s["target_correct"], s["total"]),
            "amount_acc": _rate(s["amount_correct"], s["total"]),
            "launch_total": s["total"],
        }
    return out


def _print_metrics(prefix, metrics):
    print(
        f"{prefix}: stop={metrics['stop_acc']:.1%} "
        f"src={metrics['source_acc']:.1%} "
        f"src@3={metrics.get('source_top3_acc', float('nan')):.1%} "
        f"tgt={metrics['target_acc']:.1%} "
        f"amt={metrics['amount_acc']:.1%} exact={metrics['launch_exact']:.1%} "
        f"launch_recall={metrics.get('stop_launch_recall', float('nan')):.1%} "
        f"p_stop={metrics.get('mean_p_stop', float('nan')):.3f} "
        f"launches={metrics['launch_total']} stops={metrics['stop_total']}"
    )
    diag = metrics.get("stop_diag")
    if diag:
        best = diag["best_threshold"]
        ctx = diag["by_context"]
        bits = []
        for name in ("hold", "first_launch", "continue", "terminal_stop"):
            row = ctx.get(name, {})
            if row.get("n", 0):
                bits.append(f"{name}=n{row['n']}:p50={row['p50']:.3f}")
        print(
            f"{prefix} stop diag: best_t={best['threshold']:.3f} "
            f"best_acc={best['acc']:.1%} " + " ".join(bits)
        )
        step_bits = []
        for step, row in diag["by_step"].items():
            step_bits.append(
                f"k{step}:n{row['n']}/true_stop={row['teacher_stop_rate']:.1%}"
                f"/p50={row['p50']:.3f}/acc50={row['acc_at_0.5']:.1%}"
            )
        if step_bits:
            print(f"{prefix} stop by step: " + " ".join(step_bits))
        sweep = " ".join(
            f"t{t}:stop={row['pred_stop_rate']:.1%}/acc={row['acc']:.1%}"
            for t, row in diag["threshold_sweep"].items()
        )
        print(f"{prefix} stop threshold sweep: {sweep}")
    phase_bits = [
        f"{ph}={acc:.1%}" for ph, acc in metrics["phase_target_acc"].items()
        if not np.isnan(acc)
    ]
    if phase_bits:
        print(f"{prefix} target by phase: " + " ".join(phase_bits))
    source_diag = metrics.get("source_diag") or {}
    source_phase = source_diag.get("by_phase") or {}
    phase_bits = []
    for ph, row in source_phase.items():
        if row.get("launch_total", 0) and not np.isnan(row["source_acc"]):
            phase_bits.append(
                f"{ph}={row['source_acc']:.1%}/@3={row['source_top3_acc']:.1%}")
    if phase_bits:
        print(f"{prefix} source by phase: " + " ".join(phase_bits))
    step_bits = []
    for step, row in (source_diag.get("by_step") or {}).items():
        step_bits.append(
            f"k{step}:n{row['launch_total']}/src={row['source_acc']:.1%}"
            f"/@3={row['source_top3_acc']:.1%}")
    if step_bits:
        print(f"{prefix} source by step: " + " ".join(step_bits))
    legal_bits = []
    for name, row in (source_diag.get("by_legal_sources") or {}).items():
        legal_bits.append(
            f"{name}:n{row['launch_total']}/src={row['source_acc']:.1%}"
            f"/@3={row['source_top3_acc']:.1%}")
    if legal_bits:
        print(f"{prefix} source by legal count: " + " ".join(legal_bits))
    conditioned = source_diag.get("conditioned") or {}
    cond_bits = []
    for name in ("src_ok", "src_bad"):
        row = conditioned.get(name)
        if row and row.get("launch_total", 0):
            cond_bits.append(
                f"{name}:n{row['launch_total']}/tgt={row['target_acc']:.1%}"
                f"/amt={row['amount_acc']:.1%}")
    if cond_bits:
        print(f"{prefix} conditioned: " + " ".join(cond_bits))


def _param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="*",
                    help="folder(s) of downloaded *.json episode replays; "
                         "default: orbit-wars-episodes-*")
    ap.add_argument("--episodes", dest="episodes_folder",
                    help="folder or glob of downloaded *.json episode replays")
    ap.add_argument("--agent", default="winning",
                    help="'winning' (default), 'all', 'auto', or exact TeamName")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--min-teacher-games", type=int, default=2)
    ap.add_argument("--hold-ratio", type=float, default=0.25,
                    help="fraction of no-launch turns to keep")
    ap.add_argument("--strict-amount", action="store_true",
                    help="drop launches that do not closely match an amount bucket")
    ap.add_argument("--trust-replay-actions", action="store_true",
                    help="speed up cache creation by trusting logged replay launches "
                         "after source/target/amount inversion, skipping the extra "
                         "aim_angle confirm pass")
    ap.add_argument("--max-records", type=int, default=None,
                    help="limit replay records for smoke runs")
    ap.add_argument("--build-workers", type=int, default=1,
                    help="Parallel workers for replay featurization/inversion")
    ap.add_argument("--progress-every", type=int, default=5000,
                    help="Print dataset-build progress every N records/submissions")
    ap.add_argument("--cache-save-every", type=int, default=1000,
                    help="Legacy no-op; BC caches are saved once per episode shard")
    ap.add_argument("--cache-dir", default=None,
                    help="BC cache root/signature dir/flat npz dir; useful for /kaggle/input datasets")
    ap.add_argument("--from-cache", action="store_true",
                    help="train directly from existing shards in --cache-dir; "
                         "does not scan replay JSON folders or rebuild caches")
    ap.add_argument("--cache-readonly", action="store_true",
                    help="fail if cache shards are missing instead of rebuilding/writing")
    ap.add_argument("--preload-cache", action="store_true",
                    help="load packed cache arrays into RAM once before training; "
                         "faster on high-RAM machines, but can use 10+ GiB")
    ap.add_argument("--no-cache", action="store_true",
                    help="Disable BC example cache read/write")
    ap.add_argument("--rebuild-cache", action="store_true",
                    help="Rebuild cached BC examples even if a matching cache exists")
    ap.add_argument("--cache-only", action="store_true",
                    help="validate/build cache shards and exit before training")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=5,
                    help="evaluate test split every N epochs; 0 disables epoch eval")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--source-edges", action="store_true",
                    help="use outgoing edge summaries in the source head")
    ap.add_argument("--target-inbound", action="store_true",
                    help="feed per-target committed-inbound this turn into the "
                         "target head (in-turn focus; WS1 decoder fix)")
    ap.add_argument("--planet-attn", action="store_true",
                    help="add one masked self-attention block over planet embeddings")
    ap.add_argument("--planet-attn-heads", type=int, default=4,
                    help="attention heads for --planet-attn")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stop-pos-weight", type=float, default=1.0,
                    help="pos_weight on the stop=1 class in the stop-head BCE. "
                         "<1 down-weights the dominant stop class so the head can't "
                         "collapse to 'always stop' (P(stop)->1, never launching); "
                         "try ~0.2-0.5. 1.0 = original behavior. Watch launch_recall.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=None,
                    help="set torch CPU thread count, e.g. 4 on Kaggle CPU")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save", default="rl/checkpoints/bc_policy.pt")
    args = ap.parse_args()
    global _STOP_POS_WEIGHT
    _STOP_POS_WEIGHT = args.stop_pos_weight
    if args.episodes_folder:
        if args.folder:
            ap.error("provide either positional folder or --episodes, not both")
        args.folder = [args.episodes_folder]
    if args.planet_attn and args.hidden % args.planet_attn_heads != 0:
        ap.error("--hidden must be divisible by --planet-attn-heads")
    if args.eval_every < 0:
        ap.error("--eval-every must be >= 0")
    if args.cache_readonly and args.rebuild_cache:
        ap.error("--cache-readonly cannot be combined with --rebuild-cache")
    if args.cache_readonly and args.no_cache:
        ap.error("--cache-readonly has no effect with --no-cache")
    if args.from_cache and args.no_cache:
        ap.error("--from-cache cannot be combined with --no-cache")
    if args.from_cache and args.rebuild_cache:
        ap.error("--from-cache cannot rebuild caches")
    if args.from_cache and args.max_records is not None:
        ap.error("--from-cache cannot be combined with --max-records")
    if args.from_cache and args.folder:
        print(
            f"[build] ignoring episode folder(s) for --from-cache: {args.folder}",
            flush=True,
        )
        args.folder = []
    if args.preload_cache and args.no_cache:
        ap.error("--preload-cache requires cached training")
    if args.torch_threads is not None and args.torch_threads <= 0:
        ap.error("--torch-threads must be > 0")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    folders = [] if args.from_cache else _resolve_episode_folders(args.folder)
    if args.from_cache:
        print(
            f"[build] from_cache=True agent={args.agent} "
            f"cache_dir={args.cache_dir or _default_bc_cache_root()}",
            flush=True,
        )
    else:
        print(
            f"[build] folders={folders} agent={args.agent} hold_ratio={args.hold_ratio} "
            f"workers={args.build_workers} cache={not args.no_cache} "
            f"cache_dir={args.cache_dir or _default_bc_cache_root()} "
            f"cache_readonly={args.cache_readonly}",
            flush=True,
        )
    stream_cache = args.from_cache or (args.max_records is None and not args.no_cache)
    if args.cache_only and not stream_cache:
        ap.error("--cache-only requires cached full-dataset mode (no --max-records/--no-cache)")
    if args.from_cache:
        cached = prepare_cached_dataset_from_cache(
            cache_dir=args.cache_dir,
            agent=args.agent,
        )
        build = cached.stats
        selected_agent = cached.selected_agent
        winning_only = cached.winning_only
        train_groups, test_groups = split_episode_groups(
            cached.episodes, test_frac=args.test_frac, seed=args.seed)
        train_cache_paths = cache_paths_for_groups(cached.cache_paths, train_groups)
        test_cache_paths = cache_paths_for_groups(cached.cache_paths, test_groups)
        train_count = count_cached_examples(train_cache_paths, train_groups)
        test_count = count_cached_examples(test_cache_paths, test_groups)
        use_packed_cache = all(
            path.endswith(".npz") for path in train_cache_paths + test_cache_paths)
        if args.cache_only:
            print("=== BC cache ===")
            print(
                f"agent={args.agent} selected={selected_agent} winning_only={winning_only} "
                f"records_seen={build.records_seen} examples={build.examples} "
                f"launches={build.launches} holds={build.holds}"
            )
            print(f"split train={train_count} test={test_count}")
            return
    elif stream_cache:
        cached = prepare_cached_dataset(
            folders, agent=args.agent,
            min_teacher_games=args.min_teacher_games,
            exclude=args.exclude, hold_ratio=args.hold_ratio,
            seed=args.seed, strict_amount=args.strict_amount,
            rebuild_cache=args.rebuild_cache, build_workers=args.build_workers,
            progress_every=args.progress_every,
            trust_replay_actions=args.trust_replay_actions,
            cache_dir=args.cache_dir,
            cache_readonly=args.cache_readonly,
        )
        build = cached.stats
        selected_agent = cached.selected_agent
        winning_only = cached.winning_only
        train_groups, test_groups = split_episode_groups(
            cached.episodes, test_frac=args.test_frac, seed=args.seed)
        train_cache_paths = cache_paths_for_groups(cached.cache_paths, train_groups)
        test_cache_paths = cache_paths_for_groups(cached.cache_paths, test_groups)
        train_count = count_cached_examples(train_cache_paths, train_groups)
        test_count = count_cached_examples(test_cache_paths, test_groups)
        use_packed_cache = all(
            path.endswith(".npz") for path in train_cache_paths + test_cache_paths)
        if args.cache_only:
            print("=== BC cache ===")
            print(
                f"agent={args.agent} selected={selected_agent} winning_only={winning_only} "
                f"records_seen={build.records_seen} examples={build.examples} "
                f"launches={build.launches} holds={build.holds}"
            )
            print(f"split train={train_count} test={test_count}")
            return
    else:
        examples, build, selected_agent, winning_only = build_examples(
            folders, agent=args.agent, min_teacher_games=args.min_teacher_games,
            exclude=args.exclude, hold_ratio=args.hold_ratio,
            max_records=args.max_records, seed=args.seed,
            strict_amount=args.strict_amount, use_cache=not args.no_cache,
            rebuild_cache=args.rebuild_cache, build_workers=args.build_workers,
            progress_every=args.progress_every,
            cache_save_every=args.cache_save_every,
            trust_replay_actions=args.trust_replay_actions,
            cache_dir=args.cache_dir,
            cache_readonly=args.cache_readonly,
        )
        if not examples:
            raise SystemExit("no BC examples built")
        train, test = split_by_episode(examples, test_frac=args.test_frac, seed=args.seed)
        train_count, test_count = len(train), len(test)
        use_packed_cache = False
    model = BCPolicy(
        hidden=args.hidden,
        source_edges=args.source_edges,
        planet_attn=args.planet_attn,
        planet_attn_heads=args.planet_attn_heads,
        target_inbound=args.target_inbound,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print("=== BC dataset ===")
    print(
        f"agent={args.agent} selected={selected_agent} winning_only={winning_only} "
        f"records_seen={build.records_seen} examples={build.examples} "
        f"launches={build.launches} holds={build.holds}"
    )
    print(
        f"skipped bad={build.skipped_bad_action} unmapped={build.skipped_unmapped_target} "
        f"unbucketed={build.skipped_unbucketed_amount} unconfirmed={build.skipped_unconfirmed} "
        f"approx_amount={build.approximated_amount}"
    )
    print(f"split train={train_count} test={test_count} device={device} "
          f"source_edges={args.source_edges} "
          f"target_inbound={args.target_inbound} "
          f"planet_attn={args.planet_attn} "
          f"trust_replay_actions={args.trust_replay_actions} "
          f"packed_arrays={use_packed_cache} "
          f"preload_cache={args.preload_cache} "
          f"torch_threads={torch.get_num_threads()} "
          f"params={_param_count(model):,}")

    train_packed_chunks = None
    test_packed_chunks = None
    if args.preload_cache:
        if not (stream_cache and use_packed_cache):
            raise SystemExit("--preload-cache requires packed cached training")
        train_packed_chunks = preload_packed_cache(
            train_cache_paths, train_groups, "train")
        test_packed_chunks = preload_packed_cache(
            test_cache_paths, test_groups, "test")

    last_test_metrics = None
    last_test_epoch = None
    for epoch in range(1, args.epochs + 1):
        if train_packed_chunks is not None:
            loss = train_epoch_preloaded_packed(
                model, train_packed_chunks, opt, device,
                args.batch_size, args.seed + epoch)
        elif stream_cache and use_packed_cache:
            loss = train_epoch_cached_packed(
                model, train_cache_paths, train_groups, opt, device,
                args.batch_size, args.seed + epoch)
        elif stream_cache:
            loss = train_epoch_cached(
                model, train_cache_paths, train_groups, opt, device,
                args.batch_size, args.seed + epoch)
        else:
            loss = train_epoch(model, train, opt, device, args.batch_size, args.seed + epoch)
        print(f"\nepoch {epoch} loss/decision={loss:.4f}")
        should_eval = args.eval_every > 0 and (
            epoch % args.eval_every == 0 or epoch == args.epochs)
        if should_eval:
            if test_packed_chunks is not None:
                last_test_metrics = evaluate_preloaded_packed(
                    model, test_packed_chunks, device, args.batch_size)
            elif stream_cache and use_packed_cache:
                last_test_metrics = evaluate_cached_packed(
                    model, test_cache_paths, test_groups, device, args.batch_size)
            elif stream_cache:
                last_test_metrics = evaluate_cached(
                    model, test_cache_paths, test_groups, device, args.batch_size)
            else:
                last_test_metrics = evaluate(model, test, device, args.batch_size)
            last_test_epoch = epoch
            _print_metrics("test", last_test_metrics)

    if train_packed_chunks is not None:
        train_metrics = evaluate_preloaded_packed(
            model, train_packed_chunks, device, args.batch_size)
        if last_test_epoch == args.epochs:
            test_metrics = last_test_metrics
        else:
            test_metrics = evaluate_preloaded_packed(
                model, test_packed_chunks, device, args.batch_size)
    elif stream_cache and use_packed_cache:
        train_metrics = evaluate_cached_packed(
            model, train_cache_paths, train_groups, device, args.batch_size)
        if last_test_epoch == args.epochs:
            test_metrics = last_test_metrics
        else:
            test_metrics = evaluate_cached_packed(
                model, test_cache_paths, test_groups, device, args.batch_size)
    elif stream_cache:
        train_metrics = evaluate_cached(
            model, train_cache_paths, train_groups, device, args.batch_size)
        if last_test_epoch == args.epochs:
            test_metrics = last_test_metrics
        else:
            test_metrics = evaluate_cached(
                model, test_cache_paths, test_groups, device, args.batch_size)
    else:
        train_metrics = evaluate(model, train, device, args.batch_size)
        if last_test_epoch == args.epochs:
            test_metrics = last_test_metrics
        else:
            test_metrics = evaluate(model, test, device, args.batch_size)
    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "hidden": args.hidden,
        "source_edges": args.source_edges,
        "target_inbound": args.target_inbound,
        "planet_attn": args.planet_attn,
        "planet_attn_heads": args.planet_attn_heads,
        "stop_pos_weight": args.stop_pos_weight,
        "contract_version": config.CONTRACT_VERSION,
        "amount_buckets": config.AMOUNT_BUCKETS,
        "agent": args.agent,
        "selected_agent": selected_agent,
        "winning_only": winning_only,
        "eval_every": args.eval_every,
        "cache_dir": cached.cache_dir if stream_cache else args.cache_dir,
        "preload_cache": args.preload_cache,
        "torch_threads": torch.get_num_threads(),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "build_stats": build.__dict__,
    }, args.save)
    print(f"\nsaved -> {args.save}")
    _print_metrics("train", train_metrics)
    _print_metrics("final test", test_metrics)


if __name__ == "__main__":
    main()
