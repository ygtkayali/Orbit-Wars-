"""League PPO driver (Phase-3 first full self-play run).

Trains the shaped-value `ActorCritic` against an `OpponentPool` (mirror / frozen
anchors / scripted main_agent) with the PBRS *shaped* reward path. This is where
terminal-only credit assignment breaks (full horizon + diverse opponents = max
return variance), so the run uses shaping end-to-end:

  - reward  = env shaped stream r=r_env+(g.Phi'-Phi), Phi=Phi_win (rollout shaped=True),
  - critic  = the shaped-value critic from `model.py --target shaped`
              (V_shaped=V_env-Phi), loaded INTACT (see `load_full_actor_critic`),
  - GAE     = full-episode lambda-return over that shaped stream (gae.py),
  - update  = the shared `ppo_update` (per-decision-mean entropy + KL early-stop).

Consistency is the load-bearing invariant: shaped reward <=> shaped-value critic
<=> the SAME frozen Phi_win used to warm-start it. `collect_league(shaped=True)`
refuses to run without a potential, and `test_shaped_invariance` pins the GAE
wiring. A V_env critic here would give biased advantages.

The punishing opponent is what gives shaping teeth: an overextending flood lowers
Phi, so that launch earns ~0 shaped reward and is not reinforced -- the
per-decision anti-flood signal terminal-only cannot provide. Watch launches/turn:
if it climbs unbounded the shaping is not biting (suspect a Phi/critic mismatch).

Held-out eval (learner vs new_agent + main_agent on the >=9e8 seed band, paired
seeds, Wilson CIs) is a SEPARATE harness, intentionally not built here -- training
win-rate vs the pool is not the headline metric. The in-loop proxy is the
per-opponent-kind win-rate (esp. `scripted` = vs main_agent); new_agent is kept
out of the pool so it stays an untouched benchmark.

Run:  python -m rl.train_league --ckpt rl/checkpoints/actor_critic_shaped.pt \
        --iters 200 --games-per-iter 16 --horizon 0 --save rl/checkpoints/league.pt
"""
import argparse
import os
import random

import numpy as np
import torch

from . import config
from .model import ActorCritic, load_potential
from .opponents import OpponentPool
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
    model = ActorCritic(hidden=ckpt.get("hidden", 128)).to(device)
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
                 target_kl, snapshot_every, anchor_cap, seed=0,
                 save="", save_every=0, workers=1, pwin_path=None):
    """Run `iters` league PPO iterations; return the per-iter history rows.

    `workers>1` collects each iter's games across a persistent spawn pool
    (`collect_league_parallel`); the learner/anchor weights are broadcast each iter.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    print(f"[league] iters={iters} games/iter={games_per_iter} "
          f"horizon={'full' if not horizon else horizon} weights={pool.weights} "
          f"snapshot_every={snapshot_every} anchor_cap={anchor_cap} "
          f"ent_coef={ent_coef}->{ent_coef_final} target_kl={target_kl} lr={lr} "
          f"workers={workers}", flush=True)

    history = []
    try:
        for it in range(iters):
            history.append(_league_iter(
                model, pool, opt, it, iters, games_per_iter, horizon, potential,
                device, epochs, minibatch, clip, ent_coef, ent_coef_final, vf_coef,
                target_kl, snapshot_every, anchor_cap, seed, workers, pwin_path))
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
                 target_kl, snapshot_every, anchor_cap, seed, workers, pwin_path):
    """One league iteration: collect -> ppo_update -> snapshot -> log; return row."""
    frac = it / max(1, iters - 1)
    ec = ent_coef + (ent_coef_final - ent_coef) * frac          # linear anneal

    if workers > 1:
        samples, diag = collect_league_parallel(
            model, pool, games_per_iter, horizon, seed=seed + it, device=device,
            pwin_path=pwin_path, shaped=True, workers=workers)
    else:
        samples, diag = collect_league(
            model, pool, games_per_iter, horizon, seed=seed + it, device=device,
            potential=potential, shaped=True)
    rstats = rollout_stats(samples)
    ev_pre = rstats["value_ev"]

    metrics = ppo_update(model, samples, opt, device=device, epochs=epochs,
                         minibatch=minibatch, clip=clip, ent_coef=ec,
                         vf_coef=vf_coef, target_kl=target_kl, seed=seed + it)
    ev_post = _value_ev_after(model, samples, device)

    # Snapshot the learner into the anchor pool, then cap (keep most recent).
    if snapshot_every and (it + 1) % snapshot_every == 0:
        pool.add_anchor(model)
        if anchor_cap and len(pool.anchors) > anchor_cap:
            pool.anchors = pool.anchors[-anchor_cap:]

    wr = diag["win_rate"]
    flags = _abort_watch(rstats, ev_post)
    row = {"iter": it, "ent_coef": ec, "samples": diag["samples"],
           "played": diag["played_by_kind"], "win_rate": wr,
           "launches_per_turn": rstats["launches_per_turn"],
           "adv_std": rstats["adv_std"], "adv_frac_nonzero": rstats["adv_frac_nonzero"],
           "ev_pre": ev_pre, "ev_post": ev_post, "anchors": len(pool.anchors),
           "flags": flags, **metrics}

    def _wr(k):                              # nan-safe formatting per kind
        v = wr.get(k, float("nan"))
        return "  -  " if np.isnan(v) else f"{v:.2f}"
    he = metrics["head_entropy"]
    print(f"[league] it={it:03d} win[mir/anc/scr]={_wr('mirror')}/{_wr('anchor')}/"
          f"{_wr('scripted')} launch/turn={rstats['launches_per_turn']:.2f} "
          f"ent/dec={metrics['entropy']:.3f} "
          f"[stop={he['stop']:.2f} src={he['src']:.2f} tgt={he['tgt']:.2f} amt={he['amt']:.2f}] "
          f"pol={metrics['policy_loss']:+.4f} val={metrics['value_loss']:.4f} "
          f"kl={metrics['approx_kl']:+.4f}{'*' if metrics['early_stop'] else ''} "
          f"EV={ev_pre:.2f}->{ev_post:.2f} anc={len(pool.anchors)}"
          + (f"  WARN:{','.join(flags)}" if flags else ""), flush=True)
    return row


def _save(model, history, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "hidden": model.hidden,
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
    ap.add_argument("--ent-coef", type=float, default=0.01,
                    help="per-decision entropy bonus (small; league keeps exploring)")
    ap.add_argument("--ent-coef-final", type=float, default=0.003,
                    help="anneal target (mild: retain some exploration, unlike gate-4)")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--w-mirror", type=float, default=0.5)
    ap.add_argument("--w-anchor", type=float, default=0.3)
    ap.add_argument("--w-scripted", type=float, default=0.2)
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

    pool = OpponentPool(weights={"mirror": args.w_mirror, "anchor": args.w_anchor,
                                 "scripted": args.w_scripted})

    train_league(
        model, pool, args.iters, args.games_per_iter,
        args.horizon if args.horizon > 0 else None, potential, args.device,
        args.lr, args.epochs, args.minibatch, args.clip, args.ent_coef,
        args.ent_coef_final, args.vf_coef, args.target_kl, args.snapshot_every,
        args.anchor_cap, seed=args.seed, save=args.save, save_every=args.save_every,
        workers=args.workers, pwin_path=pwin_used)


if __name__ == "__main__":
    main()
