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

# Dataset-format version: bump whenever the per-example fields change so stale
# pickles auto-miss the cache (the obs/feature CONTRACT_VERSION is unchanged).
_BC_DATASET_VERSION = "step-state-shards-1"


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
    #   step_scalars:   float32[2] -- [n_launched / K_MAX_LAUNCHES,
    #     log1p(remaining spare) / log(SHIPS_LOG_REF)]; feeds the stop head.
    step_committed: np.ndarray | None = None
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
                     seed, strict_amount):
    selected = selected_agent or "none"
    material = "|".join([
        f"contract={config.CONTRACT_VERSION}", f"fmt={_BC_DATASET_VERSION}",
        f"agent={agent}", f"selected={selected}",
        f"winning={winning_only}", f"hold={hold_ratio}",
        f"seed={seed}", f"strict={strict_amount}",
    ])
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
    try:
        st = os.stat(path)
    except OSError:
        stamp = "missing"
    else:
        stamp = f"{os.path.basename(path)}:{st.st_size}:{st.st_mtime_ns}"
    digest = hashlib.sha1(stamp.encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"{digest}.pkl")


def _load_cache(cache_path):
    try:
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)
    except FileNotFoundError:
        return None


def _save_cache(cache_path, examples, stats, complete):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "wb") as fh:
        pickle.dump(
            {"examples": examples, "stats": stats, "complete": complete},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp_path, cache_path)


def _merge_stats(total, part):
    for key, value in part.__dict__.items():
        setattr(total, key, getattr(total, key) + value)


def _snapshot_step_state(gs, masker):
    """Per-step autoregressive state at the current point in the turn's replay.

    `step_committed[r]` = ships committed so far from planet at row `r`, as a
    fraction of that planet's ships (1.0 == emptied); zero for rows that are not
    my planets. `step_scalars` = [n_launched / K_MAX_LAUNCHES,
    log1p(total spare) / log(SHIPS_LOG_REF)]. The remaining-spare term is the
    honest decode-time value (full spare before any launch), so a no-ships hold
    and a finished-launching hold are distinguishable."""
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
    scalars = np.array([
        len(masker.launches) / config.K_MAX_LAUNCHES,
        math.log1p(max(0, total_avail)) / math.log(config.SHIPS_LOG_REF),
    ], dtype=np.float32)
    return committed, scalars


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
    rec, hold_ratio, seed, strict_amount = args
    stats = BuildStats(records_seen=1)
    ex = _record_to_example(
        rec, _record_rng(seed, rec), hold_ratio, stats, strict_amount)
    return ex, stats


def _file_to_examples(path, agent_filter, winning_only, hold_ratio, seed,
                      strict_amount, max_records=None):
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
        ex, part = _record_worker((rec, hold_ratio, seed, strict_amount))
        _merge_stats(stats, part)
        if ex is not None:
            examples.append(ex)
    return examples, stats


def _build_episode_cache(args):
    path, cache_path, agent_filter, winning_only, hold_ratio, seed, strict_amount = args
    examples, stats = _file_to_examples(
        path, agent_filter, winning_only, hold_ratio, seed, strict_amount)
    _save_cache(cache_path, examples, stats, complete=True)
    return cache_path, stats.records_seen, len(examples)


def _record_to_example(rec, hold_rng, hold_ratio, stats, strict_amount):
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
        committed, scalars = _snapshot_step_state(gs, masker)
        labels.append(DecisionLabel(stop=1, step_committed=committed, step_scalars=scalars))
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

            committed, scalars = _snapshot_step_state(gs, masker)
            labels.append(DecisionLabel(
                stop=0, source=src_row, target=target_row, amount=bucket,
                source_mask=source_mask, target_mask=target_mask,
                amount_mask=amount_mask,
                step_committed=committed, step_scalars=scalars,
            ))
            if masker.confirm(src_row, target_row, bucket) <= 0:
                stats.skipped_unconfirmed += 1
                return None
            stats.launches += 1
        committed, scalars = _snapshot_step_state(gs, masker)
        labels.append(DecisionLabel(stop=1, step_committed=committed, step_scalars=scalars))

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
                   build_workers=1, progress_every=5000, cache_save_every=1000):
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
                strict_amount, max_records=remaining)
            examples.extend(part_examples)
            _merge_stats(stats, part_stats)
            if progress_every and stats.records_seen % progress_every == 0:
                print(f"[build] records={stats.records_seen} examples={len(examples)} "
                      f"launches={stats.launches} elapsed={time.time() - t0:.1f}s",
                      flush=True)
        return examples, stats, agent_filter, winning_only

    signature = _cache_signature(
        agent, agent_filter, winning_only, hold_ratio, seed, strict_amount)
    cache_dir = os.path.join(_CACHE_DIR, "bc_train", signature)
    cache_of = {path: _episode_cache_path(cache_dir, path) for path in paths}
    todo = []

    if use_cache:
        for path in paths:
            cache_path = cache_of[path]
            if rebuild_cache or not os.path.exists(cache_path):
                todo.append(path)
                continue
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
        print(f"[cache] building {len(todo)} episode shard(s)", flush=True)
        if use_cache and build_workers > 1 and len(todo) > 1:
            jobs = [
                (path, cache_of[path], agent_filter, winning_only,
                 hold_ratio, seed, strict_amount)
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
                    path, agent_filter, winning_only, hold_ratio, seed, strict_amount)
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
                           progress_every=5000):
    """Ensure per-episode shards exist, then summarize them without retaining
    examples. Training/eval can stream the returned `cache_paths` shard-by-shard."""
    folders = _resolve_episode_folders(folder)
    agent_filter, winning_only = _agent_filter(folders, agent, min_teacher_games, exclude)
    paths = _episode_paths(folders)
    signature = _cache_signature(
        agent, agent_filter, winning_only, hold_ratio, seed, strict_amount)
    cache_dir = os.path.join(_CACHE_DIR, "bc_train", signature)
    cache_of = {path: _episode_cache_path(cache_dir, path) for path in paths}
    todo = []
    t0 = time.time()

    for path in paths:
        cache_path = cache_of[path]
        if rebuild_cache or not os.path.exists(cache_path):
            todo.append(path)
            continue
        payload = _load_cache(cache_path)
        if payload is None or not payload.get("complete", True):
            todo.append(path)

    print(f"[cache] found {len(paths) - len(todo)}/{len(paths)} episode shards "
          f"under {cache_dir} in {time.time() - t0:.1f}s", flush=True)

    if todo:
        print(f"[cache] building {len(todo)} episode shard(s)", flush=True)
        if build_workers > 1 and len(todo) > 1:
            jobs = [
                (path, cache_of[path], agent_filter, winning_only,
                 hold_ratio, seed, strict_amount)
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
                    path, agent_filter, winning_only, hold_ratio, seed, strict_amount)
                _save_cache(cache_of[path], part_examples, part_stats, complete=True)
                if progress_every and i % max(1, progress_every) == 0:
                    print(f"[build] shards={i}/{len(todo)} "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)

    stats = BuildStats()
    episodes = set()
    cache_paths = [cache_of[path] for path in paths]
    for cache_path in cache_paths:
        payload = _load_cache(cache_path)
        if payload is None or not payload.get("complete", True):
            raise SystemExit(f"incomplete BC cache shard: {cache_path}")
        _merge_stats(stats, payload["stats"])
        for ex in payload["examples"]:
            episodes.add(ex.episode)

    print(f"[cache] ready: shards={len(cache_paths)} records={stats.records_seen} "
          f"examples={stats.examples} -> {cache_dir}", flush=True)
    return CachedDataset(cache_dir, cache_paths, stats, agent_filter,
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

    def __init__(self, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.planet = nn.Sequential(
            nn.Linear(contract.DP, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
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
        self.source_score = nn.Linear(hidden, 1)
        self.target_ctx = nn.Linear(hidden, hidden)
        self.target_src = nn.Linear(hidden, hidden)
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
        f = self.fleet(batch["fleets"])
        p_pool = self._masked_mean(p, batch["planet_mask"])
        f_pool = self._masked_mean(f, batch["fleet_mask"])
        g = self.glob(batch["glob"])
        ctx = self.ctx(torch.cat([p_pool, f_pool, g], dim=-1))
        return p, ctx

    def stop_logits(self, ctx, step_scalars):
        step_h = torch.tanh(self.step_proj(step_scalars))
        return self.stop(torch.cat([ctx, step_h], dim=-1)).squeeze(-1)

    def source_logits(self, planet_h, ctx, committed):
        c = self.source_committed(committed.unsqueeze(-1))
        h = torch.tanh(planet_h + c + self.source_ctx(ctx).unsqueeze(1))
        return self.source_score(h).squeeze(-1)

    def target_logits(self, planet_h, ctx, edges, source_idx):
        batch_idx = torch.arange(planet_h.size(0), device=planet_h.device)
        src_h = planet_h[batch_idx, source_idx]
        edge_h = self.edge(edges[batch_idx, source_idx])
        h = torch.tanh(
            planet_h + edge_h + self.target_ctx(ctx).unsqueeze(1)
            + self.target_src(src_h).unsqueeze(1)
        )
        return self.target_score(h).squeeze(-1)

    def amount_logits(self, planet_h, ctx, edges, source_idx, target_idx):
        batch_idx = torch.arange(planet_h.size(0), device=planet_h.device)
        src_h = planet_h[batch_idx, source_idx]
        tgt_h = planet_h[batch_idx, target_idx]
        edge_raw = edges[batch_idx, source_idx, target_idx]
        edge_h = self.edge(edge_raw)
        return self.amount(torch.cat([ctx, src_h, tgt_h, edge_h, edge_raw], dim=-1))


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


def _masked_cross_entropy(logits, labels, mask):
    masked = logits.masked_fill(~mask, -1e9)
    return F.cross_entropy(masked, labels)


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
        loss = loss + F.binary_cross_entropy_with_logits(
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

        src_logits = model.source_logits(planet_h[li], ctx[li], src_committed)
        loss = loss + _masked_cross_entropy(src_logits, src_y, src_mask)
        tgt_logits = model.target_logits(planet_h[li], ctx[li], batch["edges"][li], src_y)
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
        "launch_exact": 0, "launch_total": 0,
        "stop_probs": [], "stop_labels": [], "stop_contexts": [], "stop_steps": [],
        "phase": {ph: {"target_correct": 0, "launch_total": 0} for ph in phase.PHASES},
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
            src_logits = model.source_logits(planet_h[one], ctx[one], src_committed)
            src_pred = int(src_logits.masked_fill(~src_mask, -1e9).argmax(dim=-1).item())
            tgt_logits = model.target_logits(
                planet_h[one], ctx[one], batch["edges"][one],
                torch.tensor([d.source], device=device))
            tgt_pred = int(tgt_logits.masked_fill(~tgt_mask, -1e9).argmax(dim=-1).item())
            amt_logits = model.amount_logits(
                planet_h[one], ctx[one], batch["edges"][one],
                torch.tensor([d.source], device=device),
                torch.tensor([d.target], device=device))
            amt_pred = int(amt_logits.masked_fill(~amt_mask, -1e9).argmax(dim=-1).item())
            src_ok = src_pred == d.source
            tgt_ok = tgt_pred == d.target
            amt_ok = amt_pred == d.amount
            stats["source_correct"] += int(src_ok)
            stats["target_correct"] += int(tgt_ok)
            stats["amount_correct"] += int(amt_ok)
            stats["launch_exact"] += int(src_ok and tgt_ok and amt_ok)
            stats["launch_total"] += 1
            ph = batch_examples[local_i].phase
            if ph in stats["phase"]:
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


def count_cached_examples(cache_paths, groups):
    total = 0
    for cache_path in cache_paths:
        payload = _load_cache(cache_path)
        total += sum(1 for ex in payload["examples"] if ex.episode in groups)
    return total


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


def _rates(stats):
    launch_total = stats["launch_total"]
    out = {
        "stop_acc": _rate(stats["stop_correct"], stats["stop_total"]),
        "source_acc": _rate(stats["source_correct"], launch_total),
        "target_acc": _rate(stats["target_correct"], launch_total),
        "amount_acc": _rate(stats["amount_correct"], launch_total),
        "launch_exact": _rate(stats["launch_exact"], launch_total),
        "launch_total": launch_total,
        "stop_total": stats["stop_total"],
        "phase_target_acc": {},
    }
    if stats.get("stop_probs"):
        out["stop_diag"] = _stop_diag(
            stats["stop_probs"], stats["stop_labels"],
            stats["stop_contexts"], stats["stop_steps"])
    for ph, s in stats["phase"].items():
        out["phase_target_acc"][ph] = _rate(s["target_correct"], s["launch_total"])
    return out


def _print_metrics(prefix, metrics):
    print(
        f"{prefix}: stop={metrics['stop_acc']:.1%} "
        f"src={metrics['source_acc']:.1%} tgt={metrics['target_acc']:.1%} "
        f"amt={metrics['amount_acc']:.1%} exact={metrics['launch_exact']:.1%} "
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
    ap.add_argument("--max-records", type=int, default=None,
                    help="limit replay records for smoke runs")
    ap.add_argument("--build-workers", type=int, default=1,
                    help="Parallel workers for replay featurization/inversion")
    ap.add_argument("--progress-every", type=int, default=5000,
                    help="Print dataset-build progress every N records/submissions")
    ap.add_argument("--cache-save-every", type=int, default=1000,
                    help="Legacy no-op; BC caches are saved once per episode shard")
    ap.add_argument("--no-cache", action="store_true",
                    help="Disable BC example cache read/write")
    ap.add_argument("--rebuild-cache", action="store_true",
                    help="Rebuild cached BC examples even if a matching cache exists")
    ap.add_argument("--cache-only", action="store_true",
                    help="validate/build cache shards and exit before training")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save", default="rl/checkpoints/bc_policy.pt")
    args = ap.parse_args()
    if args.episodes_folder:
        if args.folder:
            ap.error("provide either positional folder or --episodes, not both")
        args.folder = [args.episodes_folder]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    folders = _resolve_episode_folders(args.folder)
    print(
        f"[build] folders={folders} agent={args.agent} hold_ratio={args.hold_ratio} "
        f"workers={args.build_workers} cache={not args.no_cache}",
        flush=True,
    )
    stream_cache = args.max_records is None and not args.no_cache
    if args.cache_only and not stream_cache:
        ap.error("--cache-only requires cached full-dataset mode (no --max-records/--no-cache)")
    if stream_cache:
        cached = prepare_cached_dataset(
            folders, agent=args.agent,
            min_teacher_games=args.min_teacher_games,
            exclude=args.exclude, hold_ratio=args.hold_ratio,
            seed=args.seed, strict_amount=args.strict_amount,
            rebuild_cache=args.rebuild_cache, build_workers=args.build_workers,
            progress_every=args.progress_every,
        )
        build = cached.stats
        selected_agent = cached.selected_agent
        winning_only = cached.winning_only
        train_groups, test_groups = split_episode_groups(
            cached.episodes, test_frac=args.test_frac, seed=args.seed)
        train_count = count_cached_examples(cached.cache_paths, train_groups)
        test_count = count_cached_examples(cached.cache_paths, test_groups)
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
        )
        if not examples:
            raise SystemExit("no BC examples built")
        train, test = split_by_episode(examples, test_frac=args.test_frac, seed=args.seed)
        train_count, test_count = len(train), len(test)
    model = BCPolicy(hidden=args.hidden).to(device)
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
          f"params={_param_count(model):,}")

    for epoch in range(1, args.epochs + 1):
        if stream_cache:
            loss = train_epoch_cached(
                model, cached.cache_paths, train_groups, opt, device,
                args.batch_size, args.seed + epoch)
            metrics = evaluate_cached(
                model, cached.cache_paths, test_groups, device, args.batch_size)
        else:
            loss = train_epoch(model, train, opt, device, args.batch_size, args.seed + epoch)
            metrics = evaluate(model, test, device, args.batch_size)
        print(f"\nepoch {epoch} loss/decision={loss:.4f}")
        _print_metrics("test", metrics)

    if stream_cache:
        train_metrics = evaluate_cached(
            model, cached.cache_paths, train_groups, device, args.batch_size)
        test_metrics = evaluate_cached(
            model, cached.cache_paths, test_groups, device, args.batch_size)
    else:
        train_metrics = evaluate(model, train, device, args.batch_size)
        test_metrics = evaluate(model, test, device, args.batch_size)
    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "hidden": args.hidden,
        "contract_version": config.CONTRACT_VERSION,
        "amount_buckets": config.AMOUNT_BUCKETS,
        "agent": args.agent,
        "selected_agent": selected_agent,
        "winning_only": winning_only,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "build_stats": build.__dict__,
    }, args.save)
    print(f"\nsaved -> {args.save}")
    _print_metrics("train", train_metrics)
    _print_metrics("final test", test_metrics)


if __name__ == "__main__":
    main()
