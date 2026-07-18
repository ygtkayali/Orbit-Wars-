"""V4.3 gate: batched collector feeds the existing PPO update unchanged.

(1) log-prob recompute: turn_stats(model, rec) at the rollout model reproduces
    the recorded summed log-probs (the PPO recompute is exact at theta_rollout).
(2) episode_gae + ppo_update run on the arena episodes and return finite metrics
    with gradients flowing (one update step).

Run:  python -m prod_rl.arena.verify_arena_ppo
"""
from __future__ import annotations

import argparse

import torch

from ..constants import PPO_TEMPERATURE, STAGE_TARGETS
from ..critic import ShapedCritic
from prod_rl.archive.residual.driver import turn_stats
from prod_rl.archive.residual.policy import ResidualScorer
from prod_rl.archive.residual.train_ppo import ppo_update
from .rollout_batched import collect_arena_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=770_000)
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--critic-ckpt", default="prod_rl/checkpoints/critic_shaped.pt")
    args = ap.parse_args()

    torch.manual_seed(0)
    model = ResidualScorer().eval()
    # perturb heads so residuals/stop are non-trivial (zero-init would make the
    # recompute trivially exact and the gate vacuous).
    with torch.no_grad():
        for p in list(model.head.parameters()) + list(model.stop_head.parameters()):
            p.add_(0.05 * torch.randn_like(p))
    gen = torch.Generator().manual_seed(123)
    seeds = [args.seed0 + i for i in range(args.games)]
    eps = collect_arena_episodes(model, seeds, players=args.players,
                                 temperature=PPO_TEMPERATURE, max_turns=args.max_turns,
                                 stage_targets=STAGE_TARGETS, generator=gen)
    print(f"collected {len(eps)} episodes; "
          f"records={sum(len(e.records) for e in eps)}, "
          f"turns(mean)={sum(e.turns for e in eps)/max(1,len(eps)):.0f}, "
          f"terminal={sum(e.terminal for e in eps)}/{len(eps)}")

    # (1) log-prob recompute consistency at the rollout model
    worst = 0.0; n = 0
    for ep in eps:
        for rec in ep.records:
            if not rec.actions:
                continue
            with torch.no_grad():
                lp = float(turn_stats(model, rec, PPO_TEMPERATURE)["logprob"])
            worst = max(worst, abs(lp - sum(rec.logprobs))); n += 1
    print(f"(1) logprob recompute: max |diff| {worst:.2e} over {n} records "
          f"-> {'PASS' if worst < 1e-4 else 'FAIL'}")

    # (2) ppo_update runs end-to-end
    critic = ShapedCritic()
    critic.load_state_dict(torch.load(args.critic_ckpt, weights_only=False)["state_dict"])
    opt_pi = torch.optim.Adam(model.parameters(), lr=3e-4)
    opt_v = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-2)
    m = ppo_update(model, critic, opt_pi, opt_v, eps, temperature=PPO_TEMPERATURE,
                   kl_beta=1.0, ent_coef=1e-3, epochs=2, minibatch=32, value_epochs=1)
    import math
    finite = all(math.isfinite(m[k]) for k in ("policy_loss", "entropy",
                 "kl_script", "value_loss", "ev"))
    print(f"(2) ppo_update: loss={m['policy_loss']:+.4f} ent={m['entropy']:.3f} "
          f"klS={m['kl_script']:.4f} EV={m['ev']:.2f} recs={m['records']} "
          f"-> {'PASS' if finite and m['records'] > 0 else 'FAIL'}")


if __name__ == "__main__":
    main()
