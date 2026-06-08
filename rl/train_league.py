"""League PPO driver (Phase-3 first full self-play run).

Trains the shaped-value `ActorCritic` against an `OpponentPool` (mirror / frozen
anchors / graded `static_<t>` heuristics) with the PBRS *shaped* reward path:

  - reward  = env shaped stream r=r_env+(g.Phi'-Phi), Phi=Phi_win (rollout shaped=True),
  - critic  = the shaped-value critic from `model.py --target shaped`
              (V_shaped=V_env-Phi), loaded INTACT (see `load_full_actor_critic`),
  - GAE     = full-episode lambda-return over that shaped stream (gae.py),
  - update  = the shared `ppo_update` (per-decision-mean entropy + KL early-stop).

Consistency is the load-bearing invariant: shaped reward <=> shaped-value critic
<=> the SAME frozen Phi_win used to warm-start it. `collect_league(shaped=True)`
refuses to run without a potential, and `test_shaped_invariance` pins the GAE
wiring. A V_env critic here would give biased advantages.

What actually makes the policy learn here is OPPONENT CONTRAST, not the shaping:
`test_shaped_invariance` proves the shaped path is a critic reparameterization
(V_shaped=V_env-Phi) that injects ZERO new signal into the policy gradient vs
terminal-only -- shaping only reduces value-learning variance. So the anti-flood /
skill signal has to come from winning some games and losing others. A contrast-free
pool (symmetric mirror coin-flips + co-moving anchors + a single uniformly-lost
strong scripted game) leaves the normalized advantages as outcome-noise, and the
entropy bonus diffuses the pointer heads (the observed launch drift). The
`StaticCurriculum` over `Static League/heuristic_{400,600,800}` restores that
contrast: start vs the weakest beatable tier (400 ~ barely attacks), and promote to
the next tier only once windowed win-rate clears the gate, holding the learner in
the ~0.3-0.7 band where wins and losses both exist. 1000(=main.py)/1100 are held out
until the lower tiers fall; new_agent stays out as the untouched eval benchmark.

Held-out eval (learner vs new_agent + main_agent on the >=9e8 seed band, paired
seeds, Wilson CIs) is a SEPARATE harness, intentionally not built here -- training
win-rate vs the pool is not the headline metric. The in-loop proxy is the
per-bucket win-rate (esp. `static`, which the difficulty controller self-balances
toward ~target).

Run:  python -m rl.train_league --ckpt rl/checkpoints/actor_critic_shaped.pt \
        --iters 200 --games-per-iter 16 --horizon 0 --save rl/checkpoints/league.pt
"""
import argparse
import os
import random
import time

import numpy as np
import torch

from . import config
from .model import ActorCritic, _actor_flags, load_potential
from .opponents import OpponentPool, StaticCurriculum
from .rollout import (collect_league, collect_league_parallel, rollout_stats,
                      shutdown_league_pool)
from .train_ppo import _value_ev_after, ppo_update


def load_full_actor_critic(path, device="cpu"):
    """Load a *trained* ActorCritic checkpoint with the critic intact.

    `model.load_actor_critic` re-inits the critic encoder from the actor
    (`init_from`) -- correct for a BC checkpoint, but it would DISCARD the
    warm-started shaped critic here. This does a strict full-state load instead,
    so the EV-gated shaped critic (encoder + value head) is preserved.
    """
    ckpt = torch.load(path, map_location=device)
    model = ActorCritic(**_actor_flags(ckpt)).to(device)
    model.load_state_dict(ckpt["model_state"])        # strict: actor + trained critic
    return model, ckpt


def _abort_watch(rstats, ev_post):
    """Soft health flags from the review's abort criteria (printed, not fatal):
    advantage degeneracy (the prior failure), unbounded over-launch (shaping not
    biting), and a sustained critic-EV collapse (opponent-conditioned variance)."""
    flags = []
    if rstats["adv_frac_nonzero"] < 0.05 or rstats["adv_std"] < 1e-4:
        flags.append("ADV~0(degenerate)")
    if rstats["launches_per_turn"] > 4.0:
        flags.append("LAUNCH>4(shaping not biting)")
    if not np.isnan(ev_post) and ev_post < 0.2:
        flags.append("EV<0.2(opp-cond variance)")
    return flags


def train_league(model, pool, iters, games_per_iter, horizon, potential, device,
                 lr, epochs, minibatch, clip, ent_coef, ent_coef_final, vf_coef,
                 target_kl, snapshot_every, anchor_cap, curriculum=None, seed=0,
                 save="", save_every=0, workers=1, pwin_path=None,
                 stop_bias_start=0.0, stop_bias_final=0.0):
    """Run `iters` league PPO iterations; return the per-iter history rows.

    `workers>1` collects each iter's games across a persistent spawn pool
    (`collect_league_parallel`); the learner/anchor weights are broadcast each iter.
    `curriculum` (a `StaticCurriculum`) owns the static opponent's difficulty: it
    resolves `pool.weights` (encoding the current tier+handicap) before each iter and
    is fed the iter's `static` win-rate after, nudging difficulty toward the target.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    print(f"[league] iters={iters} games/iter={games_per_iter} "
          f"horizon={'full' if not horizon else horizon} weights={pool.weights} "
          f"snapshot_every={snapshot_every} anchor_cap={anchor_cap} "
          f"ent_coef={ent_coef}->{ent_coef_final} target_kl={target_kl} lr={lr} "
          f"workers={workers}"
          + (f" stop_bias={stop_bias_start}->{stop_bias_final}"
             if (stop_bias_start or stop_bias_final) else "")
          + (f" curric={curriculum.tiers} target={curriculum.target}"
             f" up/down={curriculum.up}/{curriculum.down} gain={curriculum.gain}"
             f" floor={curriculum.strength_floor} d0={curriculum.difficulty:.2f}"
             if curriculum else ""), flush=True)

    history = []
    try:
        for it in range(iters):
            history.append(_league_iter(
                model, pool, opt, it, iters, games_per_iter, horizon, potential,
                device, epochs, minibatch, clip, ent_coef, ent_coef_final, vf_coef,
                target_kl, snapshot_every, anchor_cap, curriculum, seed, workers,
                pwin_path, stop_bias_start=stop_bias_start,
                stop_bias_final=stop_bias_final))
            if save and save_every and (it + 1) % save_every == 0:
                _save(model, history, save)
    finally:
        if workers > 1:
            shutdown_league_pool()
    if save:
        _save(model, history, save)
    return history


def _league_iter(model, pool, opt, it, iters, games_per_iter, horizon, potential,
                 device, epochs, minibatch, clip, ent_coef, ent_coef_final, vf_coef,
                 target_kl, snapshot_every, anchor_cap, curriculum, seed, workers,
                 pwin_path, stop_bias_start=0.0, stop_bias_final=0.0):
    """One league iteration: collect -> ppo_update -> snapshot -> log; return row."""
    frac = it / max(1, iters - 1)
    ec = ent_coef + (ent_coef_final - ent_coef) * frac          # linear anneal
    # STOP-head exploration bias, annealed start->final: breaks the frozen-stop
    # dead-zone early (negative => launch more on OOD states), returns to the true
    # policy as it anneals. Sampling-only (see policy.act); PPO ratio unaffected.
    sb = stop_bias_start + (stop_bias_final - stop_bias_start) * frac

    if curriculum is not None:               # resolve current static tier weights
        pool.weights = curriculum.weights()

    t_collect = time.time()
    if workers > 1:
        samples, diag = collect_league_parallel(
            model, pool, games_per_iter, horizon, seed=seed + it, device=device,
            pwin_path=pwin_path, shaped=True, workers=workers, stop_bias=sb)
    else:
        samples, diag = collect_league(
            model, pool, games_per_iter, horizon, seed=seed + it, device=device,
            potential=potential, shaped=True, stop_bias=sb)
    collect_s = time.time() - t_collect
    t_stats = time.time()
    rstats = rollout_stats(samples)
    ev_pre = rstats["value_ev"]
    stats_s = time.time() - t_stats

    t_update = time.time()
    metrics = ppo_update(model, samples, opt, device=device, epochs=epochs,
                         minibatch=minibatch, clip=clip, ent_coef=ec,
                         vf_coef=vf_coef, target_kl=target_kl, seed=seed + it)
    update_s = time.time() - t_update
    t_ev = time.time()
    ev_post = _value_ev_after(model, samples, device)
    ev_s = time.time() - t_ev

    # Snapshot the learner into the anchor pool, then cap (keep most recent).
    if snapshot_every and (it + 1) % snapshot_every == 0:
        pool.add_anchor(model)
        if anchor_cap and len(pool.anchors) > anchor_cap:
            pool.anchors = pool.anchors[-anchor_cap:]

    wr = diag["win_rate"]
    # Advance the self-balancing difficulty controller on this iter's static win-rate.
    diff, tier, strength, move = None, None, None, None
    if curriculum is not None:
        diff, tier, strength = curriculum.difficulty, curriculum.tier, curriculum.strength
        move = curriculum.update(wr, diag["terminated_by_kind"])
        if move:
            arrow = "UP" if move["new_d"] > move["old_d"] else "DOWN"
            print(f"[league] it={it:03d} DIFF {arrow} {move['old_d']:.2f}->{move['new_d']:.2f}"
                  f" (wr={move['win_rate']:.2f} -> tier {move['tier']}@{move['strength']:.2f})",
                  flush=True)
            diff = curriculum.difficulty            # report the post-move difficulty

    flags = _abort_watch(rstats, ev_post)
    row = {"iter": it, "ent_coef": ec, "stop_bias": sb, "samples": diag["samples"],
           "played": diag["played_by_kind"], "win_rate": wr,
           "launches_per_turn": rstats["launches_per_turn"],
           "adv_std": rstats["adv_std"], "adv_frac_nonzero": rstats["adv_frac_nonzero"],
           "adv_launch_corr": rstats["adv_launch_corr"],
           "ev_pre": ev_pre, "ev_post": ev_post, "anchors": len(pool.anchors),
           "time_collect_s": collect_s, "time_stats_s": stats_s,
           "time_update_s": update_s, "time_ev_s": ev_s,
           "difficulty": diff, "tier": tier, "strength": strength, "diff_move": move,
           "flags": flags, **metrics}

    def _wr(k):                              # nan-safe formatting per bucket
        v = wr.get(k, float("nan"))
        return "  -  " if np.isnan(v) else f"{v:.2f}"
    he = metrics["head_entropy"]
    _alc = rstats["adv_launch_corr"]
    print(f"[league] it={it:03d} win[mir/anc/stat]={_wr('mirror')}/{_wr('anchor')}/"
          f"{_wr('static')} launch/turn={rstats['launches_per_turn']:.2f} "
          f"adv_std={rstats['adv_std']:.3f} "
          f"corr(adv,launch)={'  -  ' if np.isnan(_alc) else f'{_alc:+.2f}'} "
          f"ent/dec={metrics['entropy']:.3f} "
          f"[stop={he['stop']:.2f} src={he['src']:.2f} tgt={he['tgt']:.2f} amt={he['amt']:.2f}] "
          f"pol={metrics['policy_loss']:+.4f} val={metrics['value_loss']:.4f} "
          f"kl={metrics['approx_kl']:+.4f}{'*' if metrics['early_stop'] else ''} "
          f"EV={ev_pre:.2f}->{ev_post:.2f} anc={len(pool.anchors)}"
          + (f" sb={sb:+.2f}" if (stop_bias_start or stop_bias_final) else "")
          + f" time[c/u/ev]={collect_s:.1f}/{update_s:.1f}/{ev_s:.1f}s"
          + (f" diff={diff:.2f}(t{tier}@{strength:.2f})" if curriculum else "")
          + (f"  WARN:{','.join(flags)}" if flags else ""), flush=True)
    print(f"[league-time] it={it:03d} collect={collect_s:.1f}s "
          f"stats={stats_s:.1f}s update={update_s:.1f}s ev={ev_s:.1f}s "
          f"total={collect_s + stats_s + update_s + ev_s:.1f}s",
          flush=True)
    return row


def _save(model, history, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "hidden": model.hidden,
                "source_edges": model.source_edges,
                "planet_attn": model.planet_attn,
                "planet_attn_heads": model.planet_attn_heads,
                "target_inbound": model.target_inbound,
                "history": history}, path)
    print(f"[league] saved -> {path} (iters={len(history)})", flush=True)


def main():
    ap = argparse.ArgumentParser(description="League PPO (shaped self-play)")
    ap.add_argument("--ckpt", default="rl/checkpoints/actor_critic_shaped.pt",
                    help="shaped-value ActorCritic checkpoint (model.py --target shaped)")
    ap.add_argument("--pwin", default="",
                    help="frozen Phi_win model (default: the checkpoint's pwin_path, "
                         "else model._DEFAULT_PWIN)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games-per-iter", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=0, help="<=0 => full (terminal-anchored)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.0,
                    help="per-decision entropy bonus. Default 0: with a contrast-free "
                         "pool the bonus was the only directional force, diffusing the "
                         "pointer heads (launch drift). Re-enable only if exploration "
                         "is the bottleneck once contrast is restored.")
    ap.add_argument("--ent-coef-final", type=float, default=0.0,
                    help="anneal target for --ent-coef (0 => no entropy bonus throughout)")
    ap.add_argument("--stop-bias", type=float, default=0.0,
                    help="initial STOP-head exploration bias (sampling-only; negative "
                         "=> launch more, to escape the frozen-stop dead-zone). Annealed "
                         "to --stop-bias-final across iters. PPO ratio unaffected.")
    ap.add_argument("--stop-bias-final", type=float, default=0.0,
                    help="anneal target for --stop-bias (default 0 => return to the "
                         "true policy by the final iter)")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--w-mirror", type=float, default=0.3,
                    help="mirror weight (reduced: symmetric self-play is contrast-free)")
    ap.add_argument("--w-anchor", type=float, default=0.2)
    ap.add_argument("--w-static", type=float, default=0.5,
                    help="total weight for the static-league tiers (split by curriculum)")
    ap.add_argument("--static-tiers", default="400,600,800",
                    help="comma-separated Static League heuristic tiers, easy->hard")
    ap.add_argument("--diff-target", type=float, default=0.5,
                    help="win-rate the difficulty controller self-balances toward")
    ap.add_argument("--diff-up", type=float, default=0.6,
                    help="windowed win-rate at/above which difficulty is pushed harder")
    ap.add_argument("--diff-down", type=float, default=0.3,
                    help="windowed win-rate at/below which difficulty is backed off (demote)")
    ap.add_argument("--diff-gain", type=float, default=0.25,
                    help="proportional step: d += gain*(win_rate-target) per move")
    ap.add_argument("--strength-floor", type=float, default=0.25,
                    help="weakest launch-budget handicap (strength at handicap=0)")
    ap.add_argument("--diff-init", type=float, default=0.0,
                    help="starting difficulty in [0, n_tiers] (floor=tier, frac=handicap)")
    ap.add_argument("--curric-window", type=int, default=4,
                    help="iters of static win-rate to average for the controller")
    ap.add_argument("--curric-min-games", type=int, default=20,
                    help="min terminated static games in-window before difficulty can move")
    ap.add_argument("--snapshot-every", type=int, default=10,
                    help="iters between freezing the learner into the anchor pool")
    ap.add_argument("--anchor-cap", type=int, default=5,
                    help="max anchors retained (oldest evicted)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel collection workers (1 => serial; persistent spawn "
                         "pool, learner weights broadcast each iter). Use ~physical cores.")
    ap.add_argument("--save", default="rl/checkpoints/league.pt")
    ap.add_argument("--save-every", type=int, default=0,
                    help="checkpoint every N iters (0 => only at the end)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, ckpt = load_full_actor_critic(args.ckpt, device=args.device)
    if ckpt.get("warmstart_config", {}).get("target") != "shaped":
        print("[warn] checkpoint is not a shaped-target critic -- advantages will be "
              "biased (shaped reward needs a shaped-value critic)", flush=True)
    pwin_path = args.pwin or ckpt.get("pwin_path") or None
    potential, pwin_used = load_potential(pwin_path) if pwin_path else load_potential()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[league] model <- {args.ckpt} hidden={model.hidden} params={n_params:,} "
          f"Phi_win={pwin_used} device={args.device}", flush=True)
    print(f"[league] train_league source={__file__}", flush=True)
    from . import geometry
    print(f"[league] geomkernel={'on' if geometry.KERNEL is not None else 'off'} "
          f"source={geometry.__file__}", flush=True)

    tiers = tuple(int(t) for t in args.static_tiers.split(",") if t.strip())
    curriculum = StaticCurriculum(
        tiers=tiers, w_mirror=args.w_mirror, w_anchor=args.w_anchor,
        w_static=args.w_static, target=args.diff_target, up=args.diff_up,
        down=args.diff_down, gain=args.diff_gain, strength_floor=args.strength_floor,
        d_init=args.diff_init, window=args.curric_window, min_games=args.curric_min_games)
    pool = OpponentPool(weights=curriculum.weights())

    train_league(
        model, pool, args.iters, args.games_per_iter,
        args.horizon if args.horizon > 0 else None, potential, args.device,
        args.lr, args.epochs, args.minibatch, args.clip, args.ent_coef,
        args.ent_coef_final, args.vf_coef, args.target_kl, args.snapshot_every,
        args.anchor_cap, curriculum=curriculum, seed=args.seed, save=args.save,
        save_every=args.save_every, workers=args.workers, pwin_path=pwin_used,
        stop_bias_start=args.stop_bias, stop_bias_final=args.stop_bias_final)


if __name__ == "__main__":
    main()
