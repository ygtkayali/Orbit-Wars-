"""ActorCritic: the BC policy (actor) plus a separate value network (Phase-3).

Actor = the BC policy (`train_bc.BCPolicy`), unchanged, so warm-started weights
transfer head-for-head. Critic = a *separate* encoder (its own planet/fleet/glob
tokens -> pooled ctx -> value head), BC-initialized but decoupled from the actor.

Why separate, not shared, for the warm-start gate: at gate #2 there is no actor
loss yet -- only value loss. Sharing the encoder would let that value loss drift
the encoder away from the cloned policy purely to fit returns, quietly degrading
the warm-start. Sharing is a sample-efficiency choice for the PPO phase (where the
actor is also training), not a constraint on clearing gate #2. At ~0.2M params a
duplicate encoder is free and cleanly decouples "can a critic predict value here"
from "is the BC policy preserved." The critic still ingests fleet tokens, so it
prices in-flight fleets -- a launch's payoff shows up in V the moment the
inbound-capturing fleet enters the state.

Two value targets (`--target`):
- "level_v_env" (gate #2): the position-level value V_env (NOT the PBRS drift):
  true terminal -> env +/-1 with V(terminal)=0; truncation -> bootstrap Phi_win(s_N).
  Far more learnable than the telescoped drift (bootstrap-0 gave EV ~0.02; level
  ~0.33 with a linear probe, ~0.75 trained). Gate: held-out EV > ~0.5.
- "shaped" (Pre-step 0 / league): the PBRS *shaped* value, so the critic predicts
  the same quantity the shaped-reward GAE will bootstrap (the consistency
  requirement before actor PPO with shaping on). With Phi(terminal)=0 the shaped
  return telescopes to G_shaped(s) = G_level_env(s) - Phi(s), so it is the level
  target minus the frozen potential at each kept state. Run it at full horizon
  (--horizon 0) so the critic is in-distribution for the league. Shaped targets are
  residuals (+ opponent variance) => lower absolute EV; gate is ~0.4 ("non-garbage")
  plus the residual-by-bin calibration check (flat offset ok, swings = miscalibrated).

EV is grouped by game (both paired self-play seats -- same map, swapped sides --
kept together so seed luck cancels rather than inflating the metric).

Phi (Phi_win, the calibrated P(win) model) is loaded frozen and used consistently
as the env shaping potential and the truncation bootstrap; it is never the live
critic (that would be circular).
"""
import argparse
import multiprocessing as mp
import os
import random
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config, contract
from .env import OrbitWarsEnv
from .policies import bc as bc_policy
from .potential import Potential
from .train_bc import BCPolicy

_DEFAULT_PWIN = "rl/offline/cache/pwin_model.joblib"


class Critic(nn.Module):
    """Separate value network: same encoder shape as the BC actor + a value head.

    Mirrors `BCPolicy`'s encoder so it can be BC-initialized via `init_from`, but
    owns its parameters so warm-start gradients never touch the actor. Ingests
    fleet tokens (the `fleet` branch) so in-flight fleets are priced into V.
    """

    def __init__(self, hidden=128, dropout=0.1):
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
        self.ctx = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU())
        # Light dropout regularizes the critic against memorizing per-game finals
        # (the ~150-game regime overfit train->0.97 / test->0.0 without it).
        self.drop = nn.Dropout(dropout)
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def encode(self, batch):
        p = self.planet(batch["planets"])
        f = self.fleet(batch["fleets"])
        p_pool = BCPolicy._masked_mean(p, batch["planet_mask"])
        f_pool = BCPolicy._masked_mean(f, batch["fleet_mask"])
        g = self.glob(batch["glob"])
        return self.drop(self.ctx(torch.cat([p_pool, f_pool, g], dim=-1)))

    def value(self, batch):
        """Scalar state value from planet/fleet/glob tokens; batched -> [B]."""
        return self.value_head(self.encode(batch)).squeeze(-1)

    def init_from(self, bc):
        """BC-initialize the critic encoder from a trained BCPolicy's encoder."""
        self.planet.load_state_dict(bc.planet.state_dict())
        self.fleet.load_state_dict(bc.fleet.state_dict())
        self.glob.load_state_dict(bc.glob.state_dict())
        self.ctx.load_state_dict(bc.ctx.state_dict())


class ActorCritic(BCPolicy):
    """BC actor (inherited) + a separate `Critic`. Actor weights are untouched
    by the value warm-start; only `self.critic` trains at gate #2."""

    def __init__(self, hidden=128, dropout=0.1, source_edges=False,
                 planet_attn=False, planet_attn_heads=4, target_inbound=False):
        super().__init__(hidden=hidden, source_edges=source_edges,
                         planet_attn=planet_attn,
                         planet_attn_heads=planet_attn_heads,
                         target_inbound=target_inbound)
        self.critic = Critic(hidden=hidden, dropout=dropout)

    def value(self, batch):
        return self.critic.value(batch)


def _actor_flags(ckpt):
    """Actor architecture flags read from a checkpoint, with byte-identical
    defaults so pre-flag checkpoints reconstruct the original (default-off) head.
    Shared by every ActorCritic loader so the actor shape can't drift between them."""
    return {
        "hidden": ckpt.get("hidden", 128),
        "source_edges": ckpt.get("source_edges", False),
        "planet_attn": ckpt.get("planet_attn", False),
        "planet_attn_heads": ckpt.get("planet_attn_heads", 4),
        "target_inbound": ckpt.get("target_inbound", False),
    }


def load_actor_critic(bc_path, device="cpu"):
    """Load BC actor weights, then BC-initialize the separate critic encoder.

    Returns (model, ckpt). Raises if any non-critic actor weight is missing or if
    the checkpoint carries unexpected keys -- either means the actor did not
    transfer cleanly and the warm-start would be invalid.
    """
    ckpt = torch.load(bc_path, map_location=device)
    model = ActorCritic(**_actor_flags(ckpt)).to(device)
    result = model.load_state_dict(ckpt["model_state"], strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("critic.")]
    if missing:
        raise ValueError(f"BC checkpoint is missing actor weights: {missing}")
    if result.unexpected_keys:
        raise ValueError(
            f"BC checkpoint has unexpected weights: {result.unexpected_keys}")
    model.critic.init_from(model)
    return model, ckpt


def load_potential(pwin_path=_DEFAULT_PWIN):
    """Load the frozen Phi_win (calibrated P(win)) as the env potential.

    Falls back to the analytic Phi0 if the model is absent (with a warning) so the
    pipeline still runs, but the gate is meant to use Phi_win.
    """
    if pwin_path and os.path.exists(pwin_path):
        from .offline.fit_pwin import WinModel
        return Potential(win_model=WinModel.load(pwin_path)), pwin_path
    print(f"[warn] Phi_win not found at {pwin_path}; using analytic Phi0", flush=True)
    return Potential(), None


def _batch_from_arrays(arrays, idx, device):
    """Critic input batch (planets/fleets/glob only -- no edges) for rows `idx`."""
    return {
        "planets": torch.as_tensor(arrays["planets"][idx], device=device),
        "planet_mask": torch.as_tensor(arrays["planet_mask"][idx], device=device),
        "fleets": torch.as_tensor(arrays["fleets"][idx], device=device),
        "fleet_mask": torch.as_tensor(arrays["fleet_mask"][idx], device=device),
        "glob": torch.as_tensor(arrays["glob"][idx], device=device),
    }


def _level_returns(length, gamma, terminal, term_r, phi_final):
    """Position-level value targets V_env(s_t) for one seat's trajectory.

    True terminal: env reward (+/-1) received at the last transition, V(terminal)=0
       => G_t = gamma**(length-1-t) * term_r.
    Truncation (no terminal): bootstrap the cut state with Phi_win(s_N)
       => G_t = gamma**(length-t) * phi_final.

    Hard invariants (asserted, not assumed): exactly one regime applies; targets
    stay O(1) (|G| <= 1) because |term_r| <= 1 and |phi_final| <= 1 and gamma < 1.
    """
    if terminal:
        anchor, exp0 = term_r, length - 1            # reward at the final transition
        assert abs(term_r) <= 1.0 + 1e-6, f"terminal reward not in [-1,1]: {term_r}"
    else:
        anchor, exp0 = phi_final, length             # bootstrap one step past the cut
        assert abs(phi_final) <= 1.0 + 1e-6, f"phi_final not in [-1,1]: {phi_final}"
    out = [(gamma ** (exp0 - t)) * anchor for t in range(length)]
    assert all(abs(g) <= 1.0 + 1e-6 for g in out), "value target left O(1) range"
    return out


def _subsample_indices(length, max_steps):
    """Up to `max_steps` evenly-spread indices over [0, length); all if it fits.

    Spreading across the trajectory keeps every game phase (early heavily-
    discounted targets through late ~=+/-1), and capping per-game memory is what
    keeps full-horizon (~499-turn) collection inside RAM."""
    if not max_steps or length <= max_steps:
        return np.arange(length)
    return np.unique(np.linspace(0, length - 1, max_steps).round().astype(int))


@torch.no_grad()
def _self_play_episode(env, model, win_potential, device, np_rng, seed,
                       max_steps_per_seat=None, target_mode="level_v_env"):
    """Roll one BC self-play game; return per-seat (critic-tensors, returns).

    Both seats are played by the shared BC actor on the *same map* -- inherently
    paired/antithetic (same seed, swapped sides), so keeping both and grouping by
    game cancels seed luck in the EV metric.

    `target_mode`:
    - "level_v_env" (gate #2): targets are the position-level value V_env (terminal
      +/-1 with V(terminal)=0; truncation bootstraps Phi_win(s_N)). `win_potential`
      (Phi_win) is consulted *only* for the truncation bootstrap; terminal-reaching
      games never call it, so Phi_win stays out of the hot loop (roadmap E3).
    - "shaped" (Pre-step 0 / league): targets are the PBRS *shaped* value. With
      Phi(terminal)=0 the discounted shaped return telescopes to
      `G_shaped(s_t) = G_level_env(s_t) - Phi(s_t)`, so the shaped target is the
      level target minus the frozen potential at each state. Phi is evaluated only
      on the *kept* subsampled rows (<= max_steps_per_seat), so it still stays off
      the per-turn path. This makes the critic predict shaped value, which is the
      consistency requirement for feeding shaped rewards into GAE.

    Returns are computed over the *full* trajectory, then only a subsample of
    rows (`max_steps_per_seat`) is kept -- bounding memory and cutting the heavy
    within-game correlation that drove the overfit.
    """
    shaped = target_mode == "shaped"
    obs = env.reset(seed=seed)
    rows = {p: {"planets": [], "planet_mask": [], "fleets": [], "fleet_mask": [],
                "glob": []} for p in env.controlled}
    gs_rows = {p: [] for p in env.controlled}      # only populated for shaped
    done = False
    info = {}
    while not done:
        actions = {}
        for p, po in obs.items():
            t = po.tensors
            rows[p]["planets"].append(t.planets)
            rows[p]["planet_mask"].append(t.planet_mask)
            rows[p]["fleets"].append(t.fleets)
            rows[p]["glob"].append(t.glob)
            rows[p]["fleet_mask"].append(t.fleet_mask)
            if shaped:
                gs_rows[p].append(po.gs)
            actions[p] = bc_policy.act(po, model, device=device, greedy=False,
                                       rng=np_rng)
        obs, _shaped, done, info = env.step(actions)

    terminal = not info.get("truncated", False)
    episodes = []
    for p in env.controlled:
        length = len(rows[p]["glob"])
        if length == 0:
            continue
        term_r = float(info["terminal_reward"][p]) if terminal else 0.0
        phi_final = 0.0 if terminal else float(win_potential(obs[p].gs))
        level = np.asarray(
            _level_returns(length, config.GAMMA, terminal, term_r, phi_final),
            dtype=np.float32)
        keep = _subsample_indices(length, max_steps_per_seat)
        if shaped:
            # G_shaped(s_t) = G_level_env(s_t) - Phi(s_t) (PBRS telescoping,
            # Phi(terminal)=0). Phi only on the kept rows -> off the hot loop.
            phi_kept = np.asarray([float(win_potential(gs_rows[p][i])) for i in keep],
                                  dtype=np.float32)
            returns = level[keep] - phi_kept
            assert np.all(np.abs(returns) <= 2.0 + 1e-6), \
                "shaped target left [-2,2] (|level|<=1, |Phi|<=1)"
        else:
            returns = level[keep]
        arrays = {k: np.stack(v)[keep].astype(
            np.float32 if k in ("planets", "fleets", "glob") else bool)
            for k, v in rows[p].items()}
        episodes.append((arrays, returns))
    return episodes, info


def collect_value_dataset(model, win_potential, device, games, horizon, seed,
                          max_steps_per_seat=None, log_every=20,
                          target_mode="level_v_env"):
    """Collect BC self-play games as per-game lists of (critic-arrays, returns).

    One env reused across games; seeds drawn from the train band (never eval).
    `horizon <= 0` => no cap (games run to engine termination at <=500, so the
    level target is the real +/-1 outcome -- the league/full-horizon setting).
    `target_mode` selects level V_env vs shaped value (see `_self_play_episode`).
    The env uses cheap analytic Phi0 for its (unused) shaping; the frozen Phi_win
    is consulted for the truncation bootstrap and, in shaped mode, for the kept-row
    potential subtraction.
    """
    cap = horizon if (horizon and horizon > 0) else None
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1), horizon=cap)
    seed_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    games_data = []        # list per game: list of (arrays, returns) for both seats
    terminal_games = 0
    for g in range(games):
        s = seed_rng.randrange(config.TRAIN_SEED_MAX)
        eps, info = _self_play_episode(env, model, win_potential, device, np_rng, s,
                                       max_steps_per_seat=max_steps_per_seat,
                                       target_mode=target_mode)
        if eps:
            games_data.append(eps)
        terminal_games += int(not info.get("truncated", False))
        if log_every and (g + 1) % log_every == 0:
            n_steps = sum(r.shape[0] for game in games_data for _, r in game)
            print(f"[collect] games={g + 1}/{games} kept={len(games_data)} "
                  f"steps={n_steps} terminal={terminal_games}", flush=True)
    return games_data


def _collect_worker(args):
    """One worker process: load the BC actor + Phi_win locally, play a seed chunk.

    The policy lives in the worker (only numpy (arrays, returns) cross the process
    boundary -- never GameState/tensors per step), mirroring vec_env's runner. CPU
    + single-threaded torch so N workers don't oversubscribe the cores.
    """
    (seeds, bc_path, pwin_path, horizon, max_steps_per_seat,
     target_mode, worker_seed) = args
    torch.set_num_threads(1)
    model, _ = load_actor_critic(bc_path, device="cpu")
    model.eval()
    potential, _ = load_potential(pwin_path)
    cap = horizon if (horizon and horizon > 0) else None
    env = OrbitWarsEnv(num_agents=2, controlled=(0, 1), horizon=cap)
    np_rng = np.random.default_rng(worker_seed)
    games_data, terminal_games = [], 0
    for s in seeds:
        eps, info = _self_play_episode(env, model, potential, "cpu", np_rng, s,
                                       max_steps_per_seat=max_steps_per_seat,
                                       target_mode=target_mode)
        if eps:
            games_data.append(eps)
        terminal_games += int(not info.get("truncated", False))
    return games_data, terminal_games


def collect_value_dataset_parallel(bc_path, pwin_path, games, horizon, seed,
                                   max_steps_per_seat=None,
                                   target_mode="level_v_env", workers=None):
    """Parallel `collect_value_dataset`: same per-game (arrays, returns) output,
    fanned across worker processes. Seeds are drawn once in the parent (one
    Random(seed)) then chunked, so the seed set is reproducible regardless of
    worker count; each worker gets its own deterministic actor RNG. Workers reload
    the BC actor + Phi_win from disk (paths, not pickled live objects).
    """
    workers = workers or os.cpu_count() or 1
    seed_rng = random.Random(seed)
    seeds = [seed_rng.randrange(config.TRAIN_SEED_MAX) for _ in range(games)]
    chunks = [seeds[i::workers] for i in range(workers)]
    args = [(c, bc_path, pwin_path, horizon, max_steps_per_seat, target_mode,
             seed + 1 + i) for i, c in enumerate(chunks) if c]

    t0 = time.time()
    games_data, terminal_games = [], 0
    if len(args) == 1:
        gd, tg = _collect_worker(args[0])
        games_data, terminal_games = gd, tg
    else:
        # spawn (not fork): the parent has already started torch/kaggle threads,
        # and fork-after-threads deadlocks the child. Workers reload from disk, so
        # a fresh interpreter per worker is correct anyway.
        with ProcessPoolExecutor(max_workers=len(args),
                                 mp_context=mp.get_context("spawn")) as ex:
            for gd, tg in ex.map(_collect_worker, args):
                games_data.extend(gd)
                terminal_games += tg
    wall = time.time() - t0
    n_steps = sum(r.shape[0] for game in games_data for _, r in game)
    print(f"[collect] done games={len(games_data)}/{games} kept_steps={n_steps} "
          f"terminal={terminal_games} workers={len(args)} "
          f"wall={wall:.0f}s ({games / wall * 3600:.0f} games/hr)", flush=True)
    return games_data


def _explained_variance(returns, preds):
    """EV = 1 - Var(return - pred) / Var(return); 1.0 perfect, <=0 useless."""
    var_y = float(np.var(returns))
    if var_y == 0.0:
        return float("nan")
    return float(1.0 - np.var(returns - preds) / var_y)


def _concat_games(games):
    """Flatten a list of games (each a list of (arrays, returns)) into stacked
    arrays + a returns vector."""
    keys = ("planets", "planet_mask", "fleets", "fleet_mask", "glob")
    bufs = {k: [] for k in keys}
    rets = []
    for game in games:
        for arrays, returns in game:
            for k in keys:
                bufs[k].append(arrays[k])
            rets.append(returns)
    arrays = {k: np.concatenate(bufs[k], axis=0) for k in keys}
    return arrays, np.concatenate(rets, axis=0)


@torch.no_grad()
def _predict_value(model, arrays, returns, device, batch_size):
    """Critic predictions over all rows -> array[N] aligned with `returns`."""
    model.eval()
    preds = []
    n = returns.shape[0]
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        preds.append(model.value(_batch_from_arrays(arrays, idx, device)).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def _eval_value(model, arrays, returns, device, batch_size):
    return _explained_variance(returns, _predict_value(model, arrays, returns,
                                                        device, batch_size))


def _residual_bins(preds, returns, n_bins=10):
    """Mean residual (target - V) per predicted-value bin (the review's calibration
    sanity check). A roughly constant residual across bins => a global offset the
    online critic will absorb (proceed); a residual that swings with the bin =>
    state-dependent miscalibration. Returns a list of per-bin dicts.
    """
    preds = np.asarray(preds, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    resid = returns - preds
    order = np.argsort(preds)
    bins = np.array_split(order, min(n_bins, max(1, len(order))))
    out = []
    for b in bins:
        if b.size == 0:
            continue
        out.append({"v_mean": float(preds[b].mean()),
                    "resid_mean": float(resid[b].mean()),
                    "resid_std": float(resid[b].std()),
                    "count": int(b.size)})
    return out


def warmstart_value(model, games, device, steps, batch_size, lr, seed,
                    test_frac=0.25, weight_decay=1e-2, eval_every=None):
    """Train the separate critic to the level V_env targets (encoder trainable).

    Split is grouped by game (both paired seats of a game stay on the same side)
    so the EV metric is not inflated/deflated by seed luck. Early-stops on the
    held-out EV (restores the best critic) and uses a stronger weight decay --
    both counter the train->0.97 / test->0.0 memorization seen without them.
    Returns a metrics dict with the (best/restored) train/test explained variance.
    """
    rng = random.Random(seed)
    order = list(range(len(games)))
    rng.shuffle(order)
    n_test = max(1, int(round(len(order) * test_frac))) if len(order) > 1 else 0
    test_games = [games[i] for i in order[:n_test]]
    train_games = [games[i] for i in order[n_test:]]
    if not train_games or not test_games:
        raise SystemExit("value warm-start split is empty -- collect more games")

    train_arr, train_ret = _concat_games(train_games)
    test_arr, test_ret = _concat_games(test_games)

    opt = torch.optim.AdamW(model.critic.parameters(), lr=lr,
                            weight_decay=weight_decay)
    n = train_ret.shape[0]
    np_rng = np.random.default_rng(seed)
    ret_t = torch.as_tensor(train_ret)
    if eval_every is None:
        eval_every = max(1, steps // 30)
    last_loss = float("nan")
    best_ev = -float("inf")
    best_state = None
    best_step = 0
    for step in range(steps):
        model.train()
        idx = np_rng.integers(0, n, size=min(batch_size, n))
        batch = _batch_from_arrays(train_arr, idx, device)
        target = ret_t[idx].to(device)
        v = model.value(batch)
        loss = F.mse_loss(v, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().cpu())
        if (step + 1) % eval_every == 0:
            ev = _eval_value(model, test_arr, test_ret, device, batch_size)
            if ev > best_ev:
                best_ev, best_step = ev, step + 1
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.critic.state_dict().items()}
            print(f"[warmstart] step={step + 1}/{steps} mse={last_loss:.4f} "
                  f"test_EV={ev:.3f} best={best_ev:.3f}@{best_step}", flush=True)

    if best_state is not None:                     # restore early-stop best
        model.critic.load_state_dict(best_state)
    test_preds = _predict_value(model, test_arr, test_ret, device, batch_size)
    ev_train = _eval_value(model, train_arr, train_ret, device, batch_size)
    ev_test = _explained_variance(test_ret, test_preds)
    return {
        "ev_train": ev_train, "ev_test": ev_test, "best_ev": best_ev,
        "best_step": best_step, "final_mse": last_loss,
        "train_steps_total": int(train_ret.shape[0]),
        "test_steps_total": int(test_ret.shape[0]),
        "train_games": len(train_games), "test_games": len(test_games),
        "return_mean": float(train_ret.mean()), "return_std": float(train_ret.std()),
        "residual_bins": _residual_bins(test_preds, test_ret),
    }


def main():
    ap = argparse.ArgumentParser(description="ActorCritic value warm-start (EV gate)")
    ap.add_argument("--bc", default="rl/checkpoints/bc_policy.pt",
                    help="BC checkpoint to warm-start the actor from")
    ap.add_argument("--pwin", default=_DEFAULT_PWIN,
                    help="frozen Phi_win (calibrated P(win)) model for the potential")
    ap.add_argument("--target", choices=("level_v_env", "shaped"),
                    default="level_v_env",
                    help="value target: level_v_env (gate #2) or shaped (Pre-step "
                         "0 / league: G_level - Phi(s); critic predicts shaped "
                         "value). shaped pairs with --horizon 0 (full horizon).")
    ap.add_argument("--games", type=int, default=200,
                    help="BC self-play games to collect for the value regression")
    ap.add_argument("--horizon", type=int, default=40,
                    help="curriculum horizon cap (<=0 => no cap; truncation "
                         "bootstraps Phi_win(s_N)). Use 0 for the shaped league run.")
    ap.add_argument("--max-steps-per-seat", type=int, default=64,
                    help="cap kept states per seat/game (bounds RAM on long games; "
                         "0 => keep all)")
    ap.add_argument("--steps", type=int, default=2000, help="critic gradient steps")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2,
                    help="critic weight decay (overfit guard)")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel collection worker processes (1 => in-process; "
                         "0 => os.cpu_count(); use ~physical cores to avoid "
                         "hyperthread oversubscription). Critic training stays "
                         "single-process.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save", default="rl/checkpoints/actor_critic.pt")
    args = ap.parse_args()

    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    model, _bc_ckpt = load_actor_critic(args.bc, device=device)
    potential, pwin_used = load_potential(args.pwin)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_critic = sum(p.numel() for p in model.critic.parameters())
    print(f"[model] BC actor <- {args.bc} hidden={model.hidden} params={n_params:,} "
          f"(critic={n_critic:,}) Phi_win={pwin_used} device={device}", flush=True)

    print(f"[collect] {args.games} self-play games horizon={args.horizon} "
          f"target={args.target} max_steps_per_seat={args.max_steps_per_seat} "
          f"workers={args.workers}", flush=True)
    if args.workers == 1:
        games = collect_value_dataset(model, potential, device, args.games,
                                      args.horizon, args.seed,
                                      max_steps_per_seat=args.max_steps_per_seat or None,
                                      target_mode=args.target)
    else:
        games = collect_value_dataset_parallel(
            args.bc, pwin_used, args.games, args.horizon, args.seed,
            max_steps_per_seat=args.max_steps_per_seat or None,
            target_mode=args.target,
            workers=(None if args.workers <= 0 else args.workers))
    if not games:
        raise SystemExit("no games collected")

    metrics = warmstart_value(model, games, device, args.steps, args.batch_size,
                              args.lr, args.seed, test_frac=args.test_frac,
                              weight_decay=args.weight_decay)

    # shaped targets are residuals (G_level - Phi) + opponent variance, so absolute
    # EV runs lower than the level gate -- the bar is "non-garbage" (~0.4), not 0.5.
    gate = 0.4 if args.target == "shaped" else 0.5
    label = "Pre-step 0 / league shaped" if args.target == "shaped" else "EV gate #2"
    print(f"\n=== value warm-start ({label}) ===")
    print(f"target={args.target}  return mean={metrics['return_mean']:.4f} "
          f"std={metrics['return_std']:.4f}  final_mse={metrics['final_mse']:.4f}")
    print(f"games train/test={metrics['train_games']}/{metrics['test_games']}  "
          f"steps train/test={metrics['train_steps_total']}/{metrics['test_steps_total']}")
    print(f"explained variance (early-stop best @{metrics['best_step']}): "
          f"train={metrics['ev_train']:.3f} test={metrics['ev_test']:.3f}  "
          f"(gate: test_EV > ~{gate})")
    print("residual (target-V) by predicted-V bin -- flat => global offset (ok); "
          "swings => state-dependent miscalibration:")
    for b in metrics["residual_bins"]:
        print(f"  V~{b['v_mean']:+.3f}  resid={b['resid_mean']:+.4f} "
              f"+/-{b['resid_std']:.3f}  n={b['count']}")
    print("GATE PASS" if metrics["ev_test"] > gate else "GATE NOT MET -- fix before PPO")

    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "hidden": model.hidden,
        "source_edges": model.source_edges,
        "planet_attn": model.planet_attn,
        "planet_attn_heads": model.planet_attn_heads,
        "target_inbound": model.target_inbound,
        "contract_version": config.CONTRACT_VERSION,
        "bc_path": args.bc,
        "pwin_path": pwin_used,
        "warmstart_metrics": metrics,
        "warmstart_config": {
            "games": args.games, "horizon": args.horizon, "steps": args.steps,
            "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
            "target": args.target,
        },
    }, args.save)
    print(f"\nsaved -> {args.save}")


if __name__ == "__main__":
    main()
