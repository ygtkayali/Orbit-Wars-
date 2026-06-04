"""PPO update + the single-seed overfit gate (#4) (Phase-3 component 4).

Clipped-surrogate PPO over the factored action: the per-turn log-prob is the sum
of sub-token log-probs (incl STOP), recomputed teacher-forced by `score_steps`
(the SAME primitive used at collection), so the ratio is drift-free. One advantage
per turn trains every sub-token. Advantages are batch-normalized (which also
annihilates the critic's constant short-horizon offset). Value head regresses the
GAE lambda-return; per-head entropy bonus keeps exploration.

Gate #4: overfit ONE seed -- a frozen copy of the initial policy is the opponent,
the learner plays the same map every iteration at FULL horizon (clean +/-1 win
signal, and the critic is calibrated on full-horizon states). Expect
win-rate -> ~100%, entropy down, value EV up, KL sane, policy_loss != 0.
"""
import argparse
import copy
import random

import numpy as np
import torch
from torch import nn

from . import config
from .gae import normalize_advantages
from .model import load_actor_critic
from .policy import _batch1, score_steps
from .rollout import collect_vs_opponent, rollout_stats


def ppo_update(model, samples, optimizer, device="cpu", epochs=4, minibatch=128,
               clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5, seed=0):
    """One PPO phase over `samples`; returns averaged diagnostics."""
    adv = normalize_advantages([s.advantage for s in samples])        # batch-normed
    old_logp = np.array([s.step.logp for s in samples], dtype=np.float64)
    vtarg = np.array([s.value_target for s in samples], dtype=np.float64)
    n = len(samples)
    rng = random.Random(seed)
    order = list(range(n))

    model.train()                                  # dropout on for the update
    agg = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
           "approx_kl": 0.0, "clipfrac": 0.0, "n_mb": 0}
    for _epoch in range(epochs):
        rng.shuffle(order)
        for start in range(0, n, minibatch):
            mb = order[start:start + minibatch]
            optimizer.zero_grad(set_to_none=True)
            pol = torch.zeros((), device=device)
            val = torch.zeros((), device=device)
            ent = torch.zeros((), device=device)
            kl = clipped = 0.0
            for i in mb:
                s = samples[i]
                new_logp, new_ent, _ = score_steps(model, s.step.tensors, s.step.steps, device)
                value = model.value(_batch1(s.step.tensors, device)).squeeze()
                ratio = torch.exp(new_logp - float(old_logp[i]))
                a = float(adv[i])
                surr1 = ratio * a
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * a
                pol = pol - torch.min(surr1, surr2)
                val = val + (value - float(vtarg[i])) ** 2
                ent = ent + new_ent
                kl += float(old_logp[i]) - float(new_logp.detach())
                clipped += float(abs(float(ratio.detach()) - 1.0) > clip)
            m = len(mb)
            loss = (pol + vf_coef * val - ent_coef * ent) / m
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            agg["policy_loss"] += float(pol.detach()) / m
            agg["value_loss"] += float(val.detach()) / m
            agg["entropy"] += float(ent.detach()) / m
            agg["approx_kl"] += kl / m
            agg["clipfrac"] += clipped / m
            agg["n_mb"] += 1
    k = max(1, agg.pop("n_mb"))
    return {key: v / k for key, v in agg.items()}


@torch.no_grad()
def _value_ev_after(model, samples, device):
    """Explained variance of the (updated) critic vs the GAE targets."""
    model.eval()
    v = np.array([float(model.value(_batch1(s.step.tensors, device)).item())
                  for s in samples])
    vt = np.array([s.value_target for s in samples])
    return float(1.0 - np.var(vt - v) / np.var(vt)) if np.var(vt) > 0 else float("nan")


def overfit_one_seed(model, fixed_seed, iters, games_per_iter, horizon, device,
                     lr, epochs, minibatch, clip, ent_coef, vf_coef, seed=0):
    """Gate #4 driver: drive win-rate vs a frozen initial policy -> ~100%."""
    frozen = copy.deepcopy(model)
    for p in frozen.parameters():
        p.requires_grad_(False)
    frozen.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    print(f"[gate4] fixed_seed={fixed_seed} horizon={horizon} games/iter={games_per_iter} "
          f"iters={iters} lr={lr}", flush=True)
    history = []
    for it in range(iters):
        samples, diag = collect_vs_opponent(
            model, frozen, games_per_iter, horizon, seed=seed + it, device=device,
            fixed_seed=fixed_seed)
        ev_pre = rollout_stats(samples)["value_ev"]
        metrics = ppo_update(model, samples, opt, device=device, epochs=epochs,
                             minibatch=minibatch, clip=clip, ent_coef=ent_coef,
                             vf_coef=vf_coef, seed=seed + it)
        ev_post = _value_ev_after(model, samples, device)
        row = {"iter": it, "win_rate": diag["win_rate"], "samples": diag["samples"],
               "ev_pre": ev_pre, "ev_post": ev_post, **metrics}
        history.append(row)
        print(f"[gate4] it={it:02d} win={diag['win_rate']:.2f} "
              f"entropy={metrics['entropy']:.3f} pol_loss={metrics['policy_loss']:+.4f} "
              f"val_loss={metrics['value_loss']:.4f} kl={metrics['approx_kl']:+.4f} "
              f"clipfrac={metrics['clipfrac']:.2f} EV={ev_pre:.2f}->{ev_post:.2f}", flush=True)
    return history


def main():
    ap = argparse.ArgumentParser(description="PPO single-seed overfit gate (#4)")
    ap.add_argument("--ckpt", default="rl/checkpoints/actor_critic.pt",
                    help="warm-started ActorCritic checkpoint")
    ap.add_argument("--fixed-seed", type=int, default=123456789,
                    help="the one map to overfit (train band)")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--games-per-iter", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=0, help="<=0 => full (terminal-anchored)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, _ = load_actor_critic(args.ckpt, device=args.device)
    history = overfit_one_seed(
        model, args.fixed_seed, args.iters, args.games_per_iter,
        args.horizon if args.horizon > 0 else None, args.device, args.lr,
        args.epochs, args.minibatch, args.clip, args.ent_coef, args.vf_coef,
        seed=args.seed)

    first, last = history[0], history[-1]
    print("\n=== gate #4 (single-seed overfit) ===")
    print(f"win-rate: {first['win_rate']:.2f} -> {last['win_rate']:.2f}  "
          f"entropy: {first['entropy']:.3f} -> {last['entropy']:.3f}  "
          f"EV: {first['ev_pre']:.2f} -> {last['ev_post']:.2f}")
    passed = (last["win_rate"] >= 0.9 and last["entropy"] < first["entropy"]
              and abs(last["policy_loss"]) > 1e-5)
    print("GATE PASS" if passed else "GATE NOT MET")

    if args.save:
        import os
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        torch.save({"model_state": model.state_dict(), "hidden": model.hidden,
                    "history": history}, args.save)
        print(f"saved -> {args.save}")


if __name__ == "__main__":
    main()
