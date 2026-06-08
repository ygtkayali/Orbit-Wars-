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
import multiprocessing as mp
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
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
                 max_launches, seed, greedy_seats=(), shaped=False, stop_bias=0.0):
    """Play one game; collect+GAE only the `collect_seats` trajectories.

    seat_models : dict seat->model driving that seat's decode.
    collect_seats : seats whose trajectories are recorded and GAE'd.
    value_model : critic used for the truncation bootstrap V(s_N) (the learner).
    greedy_seats : seats decoded greedily (e.g. a frozen opponent); others sample.
    stop_bias : STOP-head exploration shift, applied ONLY to the collected (learner)
        seats' sampling (not opponents, whose play should be unperturbed).
    shaped : reward source. False => *unshaped* terminal-only env reward (matches a
        V_env critic). True => the env's PBRS *shaped* stream r=r_env+(g.Phi'-Phi),
        which pairs with a shaped-value critic (V_shaped=V_env-Phi); the env MUST
        carry Phi_win (not the default Phi0) for the shaping to match that critic.
    """
    obs = env.reset(seed=seed)
    traj = {p: [] for p in collect_seats}          # TrajStep per turn
    rewards = {p: [] for p in collect_seats}        # per-turn reward (see `shaped`)
    done, info = False, {}
    while not done:
        actions = {}
        for p, po in obs.items():
            greedy = p in greedy_seats
            if p in collect_seats:
                toks, ts = npol.act(po, seat_models[p], device=device, greedy=greedy,
                                    rng=np_rng, max_launches=max_launches, collect=True,
                                    stop_bias=stop_bias)
                traj[p].append(ts)
            else:
                toks = npol.act(po, seat_models[p], device=device, greedy=greedy,
                                rng=np_rng, max_launches=max_launches, collect=False)
            actions[p] = toks
        obs, shaped_rew, done, info = env.step(actions)
        terminal_now = done and not info["truncated"]
        for p in collect_seats:
            if shaped:
                rewards[p].append(float(shaped_rew[p]))
            else:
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
                         num_agents=2, log_every=0, potential=None, shaped=False):
    """Collect `n_games` self-play games into a flat list of `Sample`s.

    `opponents` (dict seat->raw agent fn) makes remaining seats external; with
    none, all seats are controlled mirror self-play. `horizon` caps episode length
    (None = run to terminal); seeds drawn from the train band. `shaped`/`potential`
    select the PBRS shaped reward path (see `_run_episode`); shaped requires a
    `potential` (Phi_win) so the shaping matches a shaped-value critic.
    """
    if shaped and potential is None:
        raise ValueError("shaped=True requires a potential (Phi_win)")
    model.eval()        # inference: no dropout (PPO update re-enables train mode)
    controlled = tuple(p for p in range(num_agents) if not (opponents and p in opponents))
    env = OrbitWarsEnv(num_agents=num_agents, controlled=controlled, horizon=horizon,
                       opponents=opponents, potential=potential)
    seat_models = {p: model for p in controlled}
    seed_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    samples, terminal_games = [], 0
    for g in range(n_games):
        s = seed_rng.randrange(config.TRAIN_SEED_MAX)
        ep_samples, ep_diag = _run_episode(env, seat_models, set(controlled), model,
                                           np_rng, device, max_launches, s, shaped=shaped)
        samples.extend(ep_samples)
        terminal_games += int(ep_diag["terminal"])
        if log_every and (g + 1) % log_every == 0:
            print(f"[rollout] games={g + 1}/{n_games} samples={len(samples)} "
                  f"terminal={terminal_games}", flush=True)
    return samples, {"games": n_games, "terminal_games": terminal_games,
                     "samples": len(samples)}


def collect_vs_opponent(learner, frozen, n_games, horizon, seed, device="cpu",
                        max_launches=config.K_MAX_LAUNCHES, fixed_seed=None,
                        learner_seat=0, opp_greedy=False, potential=None, shaped=False):
    """Collect learner-seat trajectories vs a frozen opponent on the other seat.

    Both seats sample by default (`opp_greedy=False`) so the frozen opponent is a
    fair fixed opponent -- a *greedy* frozen self is trivially beaten by a sampling
    learner, leaving no win-rate headroom. Only the learner seat is recorded/GAE'd.
    Returns (samples, diag) with per-game `wins` (learner terminal_reward > 0) for
    the gate-#4 win-rate. `fixed_seed` reuses one map every game (single-seed
    overfit); else seeds come from the train band. `shaped`/`potential` select the
    PBRS shaped reward path (see `_run_episode`).
    """
    if shaped and potential is None:
        raise ValueError("shaped=True requires a potential (Phi_win)")
    learner.eval()
    frozen.eval()
    opp_seat = 1 - learner_seat
    env = OrbitWarsEnv(num_agents=2, controlled=(learner_seat, opp_seat),
                       horizon=horizon, potential=potential)
    seat_models = {learner_seat: learner, opp_seat: frozen}
    seed_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    greedy_seats = (opp_seat,) if opp_greedy else ()
    samples, wins, terminal_games = [], [], 0
    for g in range(n_games):
        s = fixed_seed if fixed_seed is not None else seed_rng.randrange(config.TRAIN_SEED_MAX)
        ep_samples, ep_diag = _run_episode(
            env, seat_models, {learner_seat}, learner, np_rng, device, max_launches, s,
            greedy_seats=greedy_seats, shaped=shaped)
        samples.extend(ep_samples)
        terminal_games += int(ep_diag["terminal"])
        tr = ep_diag["term_rewards"].get(learner_seat)
        if tr is not None:
            wins.append(1.0 if tr > 0 else (0.5 if tr == 0 else 0.0))
    return samples, {"games": n_games, "terminal_games": terminal_games,
                     "samples": len(samples), "wins": wins,
                     "win_rate": float(np.mean(wins)) if wins else float("nan")}


def collect_league(learner, pool, n_games, horizon, seed, device="cpu",
                   max_launches=config.K_MAX_LAUNCHES, learner_seat=0,
                   potential=None, shaped=False, stop_bias=0.0):
    """Collect learner-seat trajectories vs a per-game-sampled opponent from `pool`.

    Neural opponents (mirror/anchor) play the opponent seat via seat_models (the
    env compiles their launches). Scripted opponents (static_<t> heuristics, or
    legacy main_agent) drive the seat via the env's native `opponents=` raw-agent
    path; a FRESH adapter is sampled per game so module-global state never leaks
    across episodes. Only the learner seat is recorded/GAE'd. Returns (samples,
    diag) with per-opponent-*bucket* win-rates (mirror/anchor/static_<t>) -- the
    per-tier static win-rate is what `StaticCurriculum` gates promotion on.
    `shaped`/`potential` select the PBRS shaped reward path (see `_run_episode`).
    """
    if shaped and potential is None:
        raise ValueError("shaped=True requires a potential (Phi_win)")
    learner.eval()
    opp_seat = 1 - learner_seat
    # Two reusable envs: one with both seats controlled (neural opp), one with the
    # opponent seat driven by env.opponents (scripted opp).
    env_neural = OrbitWarsEnv(num_agents=2, controlled=(learner_seat, opp_seat),
                              horizon=horizon, potential=potential)
    env_scripted = OrbitWarsEnv(num_agents=2, controlled=(learner_seat,),
                                horizon=horizon, potential=potential)
    seed_rng = random.Random(seed)
    pool_rng = random.Random(seed + 1)
    np_rng = np.random.default_rng(seed)
    samples = []
    played = defaultdict(int)                                  # games played per bucket
    wins = defaultdict(list)                                   # outcomes, terminated only

    for g in range(n_games):
        s = seed_rng.randrange(config.TRAIN_SEED_MAX)
        mechanism, handle, bucket = pool.sample(learner, pool_rng)
        if mechanism == "scripted":
            env_scripted.opponents = {opp_seat: handle}          # fresh per game
            seat_models = {learner_seat: learner}
            eps, diag = _run_episode(env_scripted, seat_models, {learner_seat},
                                     learner, np_rng, device, max_launches, s,
                                     shaped=shaped, stop_bias=stop_bias)
        else:                                                    # neural: mirror/anchor
            seat_models = {learner_seat: learner, opp_seat: handle}
            eps, diag = _run_episode(env_neural, seat_models, {learner_seat}, learner,
                                     np_rng, device, max_launches, s, shaped=shaped,
                                     stop_bias=stop_bias)
        samples.extend(eps)
        played[bucket] += 1
        tr = diag["term_rewards"].get(learner_seat)              # None if truncated
        if tr is not None:
            wins[bucket].append(1.0 if tr > 0 else (0.5 if tr == 0 else 0.0))

    win_rate = {k: (float(np.mean(v)) if v else float("nan")) for k, v in wins.items()}
    return samples, {"games": n_games, "samples": len(samples),
                     "played_by_kind": dict(played), "win_rate": win_rate,
                     "terminated_by_kind": {k: len(v) for k, v in wins.items()}}


# -- parallel league collection ------------------------------------------------
#
# The league rollout is harder to parallelize than the warm-start collection
# (model.py): the learner UPDATES every iter, so workers need fresh weights each
# iteration, and they must return full TrajStep `Sample`s (numpy-only -> picklable).
# A *persistent* spawn pool is the key: torch/kaggle import + Phi_win load happen
# once per worker via the initializer, not per iter (per-iter spawn would re-pay
# ~15s of imports every iteration). Workers reuse collect_league wholesale on
# their game chunk; the parent merges samples + per-kind win-rates.

_WORKER_POTENTIAL = None          # set in each worker by `_league_init`
_LEAGUE_EXEC = None               # cached executor (module-global singleton)
_LEAGUE_EXEC_KEY = None           # (workers, pwin_path) the cached executor was built for


def _actor_kwargs_from_state_dict(base_kwargs, state_dict):
    """Defensively align worker ActorCritic flags with the serialized weights."""
    kwargs = dict(base_kwargs)
    if any(k.startswith("target_inbound_proj.") for k in state_dict):
        kwargs["target_inbound"] = True
    if any(k.startswith("source_edge.") for k in state_dict):
        kwargs["source_edges"] = True
    if any(k.startswith("planet_attn_block.") for k in state_dict):
        kwargs["planet_attn"] = True
    return kwargs


def _league_init(pwin_path):
    """Worker initializer: single-thread torch (no oversubscription) and load the
    frozen Phi_win ONCE per worker (reused across every iteration's tasks)."""
    global _WORKER_POTENTIAL
    torch.set_num_threads(1)
    from . import geometry
    from .model import load_potential
    _WORKER_POTENTIAL, _ = load_potential(pwin_path) if pwin_path else load_potential()
    print(f"[league-worker] geomkernel={'on' if geometry.KERNEL is not None else 'off'} "
          f"source={geometry.__file__}", flush=True)


def _league_worker(args):
    """Rebuild learner + anchors from state_dicts, then collect this chunk's games
    via the existing `collect_league` (shaped, with the worker's frozen Phi_win)."""
    from .model import ActorCritic
    from .opponents import OpponentPool, frozen_anchor
    (learner_sd, anchor_sds, actor_kwargs, weights, n_games, horizon,
     max_launches, learner_seat, shaped, stop_bias, wseed) = args

    learner_kwargs = _actor_kwargs_from_state_dict(actor_kwargs, learner_sd)
    learner = ActorCritic(**learner_kwargs)
    learner.load_state_dict(learner_sd)
    learner.eval()
    anchors = []
    for sd in anchor_sds:
        anchor_kwargs = _actor_kwargs_from_state_dict(actor_kwargs, sd)
        a = ActorCritic(**anchor_kwargs)
        a.load_state_dict(sd)
        anchors.append(frozen_anchor(a))           # freeze + eval (deep copy)
    pool = OpponentPool(weights=weights, anchors=anchors)
    return collect_league(learner, pool, n_games, horizon, seed=wseed, device="cpu",
                          max_launches=max_launches, learner_seat=learner_seat,
                          potential=_WORKER_POTENTIAL, shaped=shaped, stop_bias=stop_bias)


def _get_league_exec(workers, pwin_path):
    """Lazily build (and cache) the spawn pool. Rebuilt only if workers/pwin change."""
    global _LEAGUE_EXEC, _LEAGUE_EXEC_KEY
    key = (workers, pwin_path)
    if _LEAGUE_EXEC is not None and _LEAGUE_EXEC_KEY != key:
        shutdown_league_pool()
    if _LEAGUE_EXEC is None:
        _LEAGUE_EXEC = ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"),
            initializer=_league_init, initargs=(pwin_path,))
        _LEAGUE_EXEC_KEY = key
    return _LEAGUE_EXEC


def shutdown_league_pool():
    """Tear down the cached executor (call once at the end of training)."""
    global _LEAGUE_EXEC, _LEAGUE_EXEC_KEY
    if _LEAGUE_EXEC is not None:
        _LEAGUE_EXEC.shutdown()
        _LEAGUE_EXEC, _LEAGUE_EXEC_KEY = None, None


def _merge_league_diags(diags, n_games):
    """Merge per-worker collect_league diags. Buckets are dynamic (mirror / anchor /
    static_<t>), so the kind set is the union across workers. Win-rate is re-weighted
    by each bucket's terminated-game count (means can't be averaged directly)."""
    kinds = set()
    for d in diags:
        kinds |= set(d["played_by_kind"]) | set(d["terminated_by_kind"])
    played = {k: 0 for k in kinds}
    term = {k: 0 for k in kinds}
    wins = {k: 0.0 for k in kinds}            # reconstructed win SUM per bucket
    samples_total = 0
    for d in diags:
        samples_total += d["samples"]
        for k in kinds:
            played[k] += d["played_by_kind"].get(k, 0)
            tk = d["terminated_by_kind"].get(k, 0)
            term[k] += tk
            wr = d["win_rate"].get(k, float("nan"))
            if tk and not np.isnan(wr):
                wins[k] += wr * tk
    win_rate = {k: (wins[k] / term[k] if term[k] else float("nan")) for k in kinds}
    return {"games": n_games, "samples": samples_total, "played_by_kind": played,
            "win_rate": win_rate, "terminated_by_kind": term}


def collect_league_parallel(learner, pool, n_games, horizon, seed, device="cpu",
                            max_launches=config.K_MAX_LAUNCHES, learner_seat=0,
                            pwin_path=None, shaped=True, workers=2, stop_bias=0.0):
    """Parallel `collect_league` across a persistent spawn pool.

    The learner + current anchors are serialized (CPU state_dicts) and sent to the
    workers each call; games are split into per-worker chunks with distinct seeds.
    Returns (samples, merged_diag) with the same shape as `collect_league`. Phi_win
    is loaded once per worker (initializer), not pickled per call -- hence `pwin_path`
    rather than a potential object.
    """
    workers = max(1, min(workers, n_games))
    learner_sd = {k: v.detach().cpu() for k, v in learner.state_dict().items()}
    anchor_sds = [{k: v.detach().cpu() for k, v in a.state_dict().items()}
                  for a in pool.anchors]
    actor_kwargs = {
        "hidden": learner.hidden,
        "source_edges": learner.source_edges,
        "planet_attn": learner.planet_attn,
        "planet_attn_heads": learner.planet_attn_heads,
        "target_inbound": learner.target_inbound,
    }
    actor_kwargs = _actor_kwargs_from_state_dict(actor_kwargs, learner_sd)
    # split n_games as evenly as possible across workers
    base, extra = divmod(n_games, workers)
    chunks = [base + (1 if i < extra else 0) for i in range(workers)]
    args = [(learner_sd, anchor_sds, actor_kwargs, dict(pool.weights),
             c, horizon, max_launches, learner_seat,
             shaped, stop_bias, seed + 1 + i * 100003)
            for i, c in enumerate(chunks) if c]

    exec_ = _get_league_exec(workers, pwin_path)
    samples, diags = [], []
    for ep_samples, diag in exec_.map(_league_worker, args):
        samples.extend(ep_samples)
        diags.append(diag)
    return samples, _merge_league_diags(diags, n_games)


def rollout_stats(samples):
    """Gate-3 diagnostics: advantage distribution, value-target scale, entropy."""
    if not samples:
        return {}
    adv = np.array([s.advantage for s in samples], dtype=np.float64)
    vt = np.array([s.value_target for s in samples], dtype=np.float64)
    v = np.array([s.step.value for s in samples], dtype=np.float64)
    lc = np.array([len(s.step.tokens) for s in samples], dtype=np.float64)
    ent = {h: [] for h in _HEADS}
    for s in samples:
        for h in _HEADS:
            ent[h].append(s.step.entropies.get(h, 0.0))
    ev = float(1.0 - np.var(vt - v) / np.var(vt)) if np.var(vt) > 0 else float("nan")
    # corr(advantage, launch_count): does launching MORE co-move with advantage?
    # adv here is PRE-normalization (ppo_update batch-norms its own copy), so adv_std
    # and this correlation read the raw contrast. A strong +corr would say the
    # learner is rewarded for over-launching (the scatter failure mode); ~0 says
    # launch count is orthogonal to advantage. NaN-safe when either side is constant.
    adv_launch_corr = (float(np.corrcoef(adv, lc)[0, 1])
                       if adv.std() > 1e-12 and lc.std() > 1e-12 else float("nan"))
    return {
        "n": len(samples),
        "adv_mean": float(adv.mean()), "adv_absmean": float(np.abs(adv).mean()),
        "adv_std": float(adv.std()),
        "adv_frac_nonzero": float(np.mean(np.abs(adv) > 1e-6)),
        "adv_launch_corr": adv_launch_corr,
        "vt_min": float(vt.min()), "vt_max": float(vt.max()), "vt_mean": float(vt.mean()),
        "value_ev": ev,
        "entropy_per_head": {h: float(np.mean(ent[h])) for h in _HEADS},
        "launches_per_turn": float(lc.sum()) / len(samples),
    }
