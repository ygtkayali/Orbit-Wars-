"""Self-play trajectory collection for PPO (Phase-3 component 3).

Plays games with `NeuralPolicy` on the controlled seats (mirror self-play when no
opponents are injected), records a `TrajStep` per turn, then runs full-episode
GAE per seat to produce flat training `Sample`s (TrajStep + advantage + value
target). Both seats of a self-play game sit on the same map (paired/antithetic),
so collecting both is the cheap variance-reduction the roadmap calls for.

Reward is *unshaped* to match the V_env critic: 0 every turn except the true
terminal, where it is the env's +/-1 (`info['terminal_reward']`). Truncation is
NOT a loss -- it bootstraps `V(s_N)` (see gae.py).
"""
import random
from dataclasses import dataclass

import numpy as np
import torch

from . import config
from . import policy as npol
from .env import OrbitWarsEnv
from .gae import compute_gae

_HEADS = ("stop", "src", "tgt", "amt")


@dataclass
class Sample:
    """One turn's training datum: the recorded policy step + its GAE targets."""
    step: object          # policy.TrajStep (tensors, steps, tokens, logp, entropy, value)
    advantage: float
    value_target: float


@torch.no_grad()
def _run_episode(env, seat_models, collect_seats, value_model, np_rng, device,
                 max_launches, seed, greedy_seats=()):
    """Play one game; collect+GAE only the `collect_seats` trajectories.

    seat_models : dict seat->model driving that seat's decode.
    collect_seats : seats whose trajectories are recorded and GAE'd.
    value_model : critic used for the truncation bootstrap V(s_N) (the learner).
    greedy_seats : seats decoded greedily (e.g. a frozen opponent); others sample.
    """
    obs = env.reset(seed=seed)
    traj = {p: [] for p in collect_seats}          # TrajStep per turn
    rewards = {p: [] for p in collect_seats}        # unshaped env reward per turn
    done, info = False, {}
    while not done:
        actions = {}
        for p, po in obs.items():
            greedy = p in greedy_seats
            if p in collect_seats:
                toks, ts = npol.act(po, seat_models[p], device=device, greedy=greedy,
                                    rng=np_rng, max_launches=max_launches, collect=True)
                traj[p].append(ts)
            else:
                toks = npol.act(po, seat_models[p], device=device, greedy=greedy,
                                rng=np_rng, max_launches=max_launches, collect=False)
            actions[p] = toks
        obs, _shaped, done, info = env.step(actions)
        terminal_now = done and not info["truncated"]
        for p in collect_seats:
            rewards[p].append(float(info["terminal_reward"][p]) if terminal_now else 0.0)

    terminal = not info.get("truncated", False)
    samples, term_rewards = [], {}
    for p in collect_seats:
        steps = traj[p]
        if not steps:
            continue
        values = np.array([ts.value for ts in steps], dtype=np.float64)
        last_value = 0.0 if terminal else float(value_model.value(
            npol._batch1(obs[p].tensors, device)).item())
        adv, ret = compute_gae(rewards[p], values, last_value, terminal)
        samples.extend(Sample(ts, float(a), float(vt))
                       for ts, a, vt in zip(steps, adv, ret))
        term_rewards[p] = float(info["terminal_reward"][p]) if terminal else None
    any_seat = next(iter(collect_seats))
    return samples, {"terminal": terminal, "turns": len(traj[any_seat]),
                     "term_rewards": term_rewards}


def collect_trajectories(model, n_games, horizon, seed, device="cpu",
                         max_launches=config.K_MAX_LAUNCHES, opponents=None,
                         num_agents=2, log_every=0):
    """Collect `n_games` self-play games into a flat list of `Sample`s.

    `opponents` (dict seat->raw agent fn) makes remaining seats external; with
    none, all seats are controlled mirror self-play. `horizon` caps episode length
    (None = run to terminal); seeds drawn from the train band.
    """
    model.eval()        # inference: no dropout (PPO update re-enables train mode)
    controlled = tuple(p for p in range(num_agents) if not (opponents and p in opponents))
    env = OrbitWarsEnv(num_agents=num_agents, controlled=controlled, horizon=horizon,
                       opponents=opponents)
    seat_models = {p: model for p in controlled}
    seed_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    samples, terminal_games = [], 0
    for g in range(n_games):
        s = seed_rng.randrange(config.TRAIN_SEED_MAX)
        ep_samples, ep_diag = _run_episode(env, seat_models, set(controlled), model,
                                           np_rng, device, max_launches, s)
        samples.extend(ep_samples)
        terminal_games += int(ep_diag["terminal"])
        if log_every and (g + 1) % log_every == 0:
            print(f"[rollout] games={g + 1}/{n_games} samples={len(samples)} "
                  f"terminal={terminal_games}", flush=True)
    return samples, {"games": n_games, "terminal_games": terminal_games,
                     "samples": len(samples)}


def collect_vs_opponent(learner, frozen, n_games, horizon, seed, device="cpu",
                        max_launches=config.K_MAX_LAUNCHES, fixed_seed=None,
                        learner_seat=0, opp_greedy=False):
    """Collect learner-seat trajectories vs a frozen opponent on the other seat.

    Both seats sample by default (`opp_greedy=False`) so the frozen opponent is a
    fair fixed opponent -- a *greedy* frozen self is trivially beaten by a sampling
    learner, leaving no win-rate headroom. Only the learner seat is recorded/GAE'd.
    Returns (samples, diag) with per-game `wins` (learner terminal_reward > 0) for
    the gate-#4 win-rate. `fixed_seed` reuses one map every game (single-seed
    overfit); else seeds come from the train band.
    """
    learner.eval()
    frozen.eval()
    opp_seat = 1 - learner_seat
    env = OrbitWarsEnv(num_agents=2, controlled=(learner_seat, opp_seat),
                       horizon=horizon)
    seat_models = {learner_seat: learner, opp_seat: frozen}
    seed_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    greedy_seats = (opp_seat,) if opp_greedy else ()
    samples, wins, terminal_games = [], [], 0
    for g in range(n_games):
        s = fixed_seed if fixed_seed is not None else seed_rng.randrange(config.TRAIN_SEED_MAX)
        ep_samples, ep_diag = _run_episode(
            env, seat_models, {learner_seat}, learner, np_rng, device, max_launches, s,
            greedy_seats=greedy_seats)
        samples.extend(ep_samples)
        terminal_games += int(ep_diag["terminal"])
        tr = ep_diag["term_rewards"].get(learner_seat)
        if tr is not None:
            wins.append(1.0 if tr > 0 else (0.5 if tr == 0 else 0.0))
    return samples, {"games": n_games, "terminal_games": terminal_games,
                     "samples": len(samples), "wins": wins,
                     "win_rate": float(np.mean(wins)) if wins else float("nan")}


def collect_league(learner, pool, n_games, horizon, seed, device="cpu",
                   max_launches=config.K_MAX_LAUNCHES, learner_seat=0):
    """Collect learner-seat trajectories vs a per-game-sampled opponent from `pool`.

    Neural opponents (mirror/anchor) play the opponent seat via seat_models (the
    env compiles their launches). Scripted opponents (main_agent) drive the seat
    via the env's native `opponents=` raw-agent path; a FRESH adapter is sampled
    per game so its pending never leaks across episodes. Only the learner seat is
    recorded/GAE'd. Returns (samples, diag) with per-opponent-kind win-rates.
    """
    learner.eval()
    opp_seat = 1 - learner_seat
    # Two reusable envs: one with both seats controlled (neural opp), one with the
    # opponent seat driven by env.opponents (scripted opp).
    env_neural = OrbitWarsEnv(num_agents=2, controlled=(learner_seat, opp_seat),
                              horizon=horizon)
    env_scripted = OrbitWarsEnv(num_agents=2, controlled=(learner_seat,),
                                horizon=horizon)
    seed_rng = random.Random(seed)
    pool_rng = random.Random(seed + 1)
    np_rng = np.random.default_rng(seed)
    samples = []
    played = {"mirror": 0, "anchor": 0, "scripted": 0}        # games played per kind
    wins = {"mirror": [], "anchor": [], "scripted": []}        # only terminated games

    for g in range(n_games):
        s = seed_rng.randrange(config.TRAIN_SEED_MAX)
        kind, handle = pool.sample(learner, pool_rng)
        if kind == "scripted":
            env_scripted.opponents = {opp_seat: handle}          # fresh per game
            seat_models = {learner_seat: learner}
            eps, diag = _run_episode(env_scripted, seat_models, {learner_seat},
                                     learner, np_rng, device, max_launches, s)
            bucket = "scripted"
        else:                                                    # neural: mirror/anchor
            seat_models = {learner_seat: learner, opp_seat: handle}
            eps, diag = _run_episode(env_neural, seat_models, {learner_seat}, learner,
                                     np_rng, device, max_launches, s)
            bucket = "mirror" if handle is learner else "anchor"
        samples.extend(eps)
        played[bucket] += 1
        tr = diag["term_rewards"].get(learner_seat)              # None if truncated
        if tr is not None:
            wins[bucket].append(1.0 if tr > 0 else (0.5 if tr == 0 else 0.0))

    win_rate = {k: (float(np.mean(v)) if v else float("nan")) for k, v in wins.items()}
    return samples, {"games": n_games, "samples": len(samples),
                     "played_by_kind": played, "win_rate": win_rate,
                     "terminated_by_kind": {k: len(v) for k, v in wins.items()}}


def rollout_stats(samples):
    """Gate-3 diagnostics: advantage distribution, value-target scale, entropy."""
    if not samples:
        return {}
    adv = np.array([s.advantage for s in samples], dtype=np.float64)
    vt = np.array([s.value_target for s in samples], dtype=np.float64)
    v = np.array([s.step.value for s in samples], dtype=np.float64)
    ent = {h: [] for h in _HEADS}
    launches = 0
    for s in samples:
        launches += len(s.step.tokens)
        for h in _HEADS:
            ent[h].append(s.step.entropies.get(h, 0.0))
    ev = float(1.0 - np.var(vt - v) / np.var(vt)) if np.var(vt) > 0 else float("nan")
    return {
        "n": len(samples),
        "adv_mean": float(adv.mean()), "adv_absmean": float(np.abs(adv).mean()),
        "adv_std": float(adv.std()),
        "adv_frac_nonzero": float(np.mean(np.abs(adv) > 1e-6)),
        "vt_min": float(vt.min()), "vt_max": float(vt.max()), "vt_mean": float(vt.mean()),
        "value_ev": ev,
        "entropy_per_head": {h: float(np.mean(ent[h])) for h in _HEADS},
        "launches_per_turn": launches / len(samples),
    }
