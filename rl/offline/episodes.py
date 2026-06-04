"""Loader for downloaded top-agent episode replays (kaggle JSON).

Each replay file holds, per step `t` and seat `p`, that seat's `observation`
(already in seat-`p` perspective: `observation["player"] == p`) and the
`action` it returned that turn (`[[from_planet, angle, ships], ...]`), plus
top-level `info.TeamNames`, `info.seed`, and final `rewards`. So every record
is a (state, action, outcome) triple from strong play.

`GameState(record["obs"])` reconstructs the full feature state for that seat
directly -- the win label `y` comes from the seat's final reward.

Note: `configuration.seed` is None in these logs; the real seed is `info.seed`.
"""
import glob
import json
import os

from .. import config
from . import decisiveness


def _win_label(reward, rewards):
    """1.0 if this seat has the unique max reward, 0.0 if it loses, 0.5 on a
    tie for the top reward (draw). Returns None if rewards are unavailable."""
    if not rewards or reward is None:
        return None
    top = max(rewards)
    if rewards.count(top) > 1:
        return 0.5 if reward == top else 0.0
    return 1.0 if reward == top else 0.0


def _final_shares(obs, n_agents):
    """Per-seat share of total (planet + fleet) ships at a given observation."""
    if not isinstance(obs, dict) or n_agents <= 0:
        return [0.0] * max(0, n_agents)
    comet = set(obs.get("comet_planet_ids", []))
    totals = [0.0] * n_agents
    for p in obs.get("planets", []):  # [id, owner, x, y, radius, ships, production]
        if len(p) < 6:
            continue
        pid, owner, ships = p[0], p[1], p[5]
        if owner is None or owner < 0 or owner >= n_agents or pid in comet:
            continue
        totals[owner] += ships
    for f in obs.get("fleets", []):  # [owner, x, y, angle, ships, id]
        if len(f) < 5:
            continue
        owner, ships = f[0], f[4]
        if owner is None or owner < 0 or owner >= n_agents:
            continue
        totals[owner] += ships
    s = sum(totals)
    return [t / s for t in totals] if s > 0 else [0.0] * n_agents


def game_meta(data, cap=None):
    """One-pass per-episode metadata: outcome, final shares, decisiveness weight.

    `weight` (see `decisiveness.game_decisiveness`) is the per-game training
    weight every downstream record carries."""
    if cap is None:
        cap = config.TOTAL_TURNS
    info = data.get("info", {}) or {}
    names = info.get("TeamNames") or []
    rewards = data.get("rewards") or []
    episode_id = data.get("id") or "?"
    steps = data.get("steps") or []
    n_steps = len(steps)
    n_agents = len(steps[0]) if steps else len(rewards)
    last_obs = steps[-1][0].get("observation") if steps else None
    final_shares = _final_shares(last_obs, n_agents)
    weight = decisiveness.game_decisiveness(rewards, final_shares, n_steps, cap)
    if rewards:
        win_idx = max(range(len(rewards)), key=lambda i: rewards[i])
        winner_share = final_shares[win_idx] if win_idx < len(final_shares) else 0.0
        others = [s for i, s in enumerate(final_shares) if i != win_idx]
        margin = winner_share - (max(others) if others else 0.0)
    else:
        win_idx, margin = None, 0.0
    return {
        "episode_id": episode_id, "team_names": names, "rewards": rewards,
        "n_steps": n_steps, "n_agents": n_agents, "final_shares": final_shares,
        "winner": win_idx, "margin": margin, "ended_early": n_steps < cap - 1,
        "weight": weight,
    }


def iter_game_meta(folder, cap=None):
    """Yield `game_meta` for every replay in `folder` (one load per file)."""
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        yield game_meta(data, cap)


def iter_records(folder, agent_filter=None, drop_draws=True, actions_only=False):
    """Yield one dict per (step, seat) across every `*.json` replay in `folder`.

    Fields: episode_id, seed, turn, seat, agent, obs, action, reward, n_agents, y.

    - `agent_filter`: keep only seats whose `info.TeamNames[seat]` matches (str
      or set/iterable of names). Use for BC teacher selection; leave None for
      Phi_win (value-under-strong-play wants all seats).
    - `drop_draws`: skip records whose seat tied for the top reward (y == 0.5).
    - `actions_only`: skip records whose `action` is empty/None (the launches
      that matter for the inversion gate and BC).
    """
    if isinstance(agent_filter, str):
        agent_filter = {agent_filter}
    elif agent_filter is not None:
        agent_filter = set(agent_filter)

    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        yield from iter_file_records(
            path, agent_filter=agent_filter, drop_draws=drop_draws,
            actions_only=actions_only,
        )


def iter_file_records(path, agent_filter=None, drop_draws=True, actions_only=False):
    """Yield one record dict per (step, seat) for a single replay file.

    Same record shape and filtering as `iter_records`; isolating one file makes
    per-episode featurization and caching independent (see `featbuild`). When
    called directly, `agent_filter` may be a str or an iterable of names."""
    if isinstance(agent_filter, str):
        agent_filter = {agent_filter}
    elif agent_filter is not None:
        agent_filter = set(agent_filter)

    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return

    info = data.get("info", {}) or {}
    names = info.get("TeamNames") or []
    seed = info.get("seed")
    rewards = data.get("rewards") or []
    episode_id = data.get("id") or os.path.splitext(os.path.basename(path))[0]
    steps = data.get("steps") or []
    n_agents = len(steps[0]) if steps else 0

    meta = game_meta(data)
    weight = meta["weight"]

    for t, step in enumerate(steps):
        for p, seat in enumerate(step):
            obs = seat.get("observation")
            if obs is None:
                continue
            action = seat.get("action")
            if actions_only and not action:
                continue
            agent = names[p] if p < len(names) else None
            if agent_filter is not None and agent not in agent_filter:
                continue
            reward = rewards[p] if p < len(rewards) else None
            y = _win_label(reward, rewards)
            if drop_draws and y == 0.5:
                continue
            yield {
                "episode_id": episode_id,
                "seed": seed,
                "turn": t,
                "seat": p,
                "agent": agent,
                "obs": obs,
                "action": action,
                "reward": reward,
                "n_agents": n_agents,
                "y": y,
                "weight": weight,
                "ended_early": meta["ended_early"],
                "margin": meta["margin"],
            }
