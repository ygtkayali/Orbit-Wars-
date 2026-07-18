"""Launch-head diagnostic (read-only): why does the per-planet PPO policy under-fire?

The folded {HOLD|target} head fires ~0.14 with a collapsed entropy (~0.2 nats) and
stays at BC's conservative prior all run. Two candidate root causes need different
fixes, so we measure which one it is BEFORE building a fix:

  R (reward-equilibrium): consolidating wins as often as firing in symmetric
     self-play -> launch decisions carry ~0 advantage -> no gradient to fire more.
     The fire rate is "correct". Fix = opponent/reward (PFSP), not the head.

  E (exploration collapse): launch decisions carry POSITIVE advantage but the fire
     rate stays flat, because the single folded categorical + single temperature
     can't explore the fire/hold axis without corrupting target choice. Fix =
     a separate entropy bonus on the HOLD-vs-fire marginal.

Discriminator: per TURN (advantage is per-turn, shared by all that turn's planet
decisions), do turns where the policy fired MORE come out better-than-expected
(positive GAE advantage)? Positive corr(launch_count, adv) => E. ~0 => R.

Also measures whether the gate is "useful as a predictor": does P(fire) rise with
the quality of the best available target (opportunity)? Flat => not discriminative.

Read-only: loads prod_rl/checkpoints/pp_ppo_best.pt; touches no model/agent/train file.
"""
import argparse
import os

import numpy as np
import torch

from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_rl.critic import ShapedCritic
from prod_rl.pp_rollout import collect_pp_league
from prod_rl.archive.residual.train_ppo import episode_gae

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoints", "pp_ppo_best.pt")


def _corr(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.size < 2 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def gate_stats(model, d, tau):
    """Recompute the folded {HOLD|target} categorical for one decision exactly as
    train_pp_ppo._pp_decision_stats. Returns per-owned-planet tensors:
    P_hold [k], best reachable target logit [k], n_reach [k], joint entropy [k]."""
    planets = d.planets[None]; pmask = d.planet_mask[None]
    fleets = d.fleets[None]; fmask = d.fleet_mask[None]
    glob = d.glob[None]; edges = d.edges[None]
    o_b = torch.zeros(d.o_src.numel(), dtype=torch.long)
    o_src = d.o_src
    emb, ctx = model.encode(planets, pmask, fleets, fmask, glob, edges)
    hold = model.hold_logits_batched(emb, ctx, o_b, o_src)            # [k]
    tl = model.target_logits_batched(emb, ctx, edges, o_b, o_src)     # [k,P]
    reach = d.reach.bool()                                            # [k,P]
    tl_m = torch.where(reach, tl, torch.full_like(tl, -1e9))
    combined = torch.cat([hold.unsqueeze(1), tl_m], dim=1) / tau      # [k,1+P]
    logp = torch.log_softmax(combined, dim=1)
    p = logp.exp()
    P_hold = p[:, 0]
    joint_ent = -(p * logp).sum(1)                                   # [k]
    best_tgt = tl_m.max(1).values                                    # [k] opportunity
    n_reach = reach.sum(1)                                           # [k]
    return P_hold, best_tgt, n_reach, joint_ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--max-turns", type=int, default=250)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)

    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    mk = ck["model_kwargs"]
    model = ArenaPerPlanetBC(**mk).eval()
    model.load_state_dict(ck["model"])
    critic = ShapedCritic().eval()
    critic.load_state_dict(ck["critic"])
    print(f"loaded {os.path.basename(args.ckpt)} iter={ck['iter']} "
          f"stored_vs_prodhigh={ck.get('eval_vs_prodhigh')}", flush=True)

    seeds = [10_000 + i for i in range(args.games)]
    specs = [[("self", None)] for _ in range(args.games)]
    controlled = [0] * args.games
    gen = torch.Generator().manual_seed(args.seed)
    print(f"collecting self-play rollout: {args.games} games, max_turns={args.max_turns}, "
          f"tau={args.tau}...", flush=True)
    eps = collect_pp_league(model, seeds, specs, controlled, players=2,
                            temperature=args.tau, max_turns=args.max_turns,
                            generator=gen, device="cpu", model_kwargs=mk)

    # per-turn (R-vs-E discriminator) and per-decision (gate) accumulators
    turn_nlaunch, turn_adv = [], []
    dec_islaunch, dec_adv, dec_pfire, dec_besttgt = [], [], [], []
    joint_ents, gate_ents = [], []
    n_dec = n_fire = 0
    for ep in eps:
        if not ep.decisions:
            continue
        _v, adv, _ret = episode_gae(ep, critic)
        for d in ep.decisions:
            a = float(adv[d.turn])
            choice = d.choice
            k = int(choice.numel())
            if k == 0:
                continue
            P_hold, best_tgt, n_reach, joint_ent = gate_stats(model, d, args.tau)
            launched = choice > 0
            turn_nlaunch.append(int(launched.sum())); turn_adv.append(a)
            for j in range(k):
                n_dec += 1
                isl = bool(launched[j]); n_fire += int(isl)
                dec_islaunch.append(isl); dec_adv.append(a)
                ph = float(P_hold[j]); pf = 1.0 - ph
                dec_pfire.append(pf)
                # binary HOLD-vs-fire marginal entropy
                ge = 0.0 if ph <= 0 or ph >= 1 else -(ph*np.log(ph) + (1-ph)*np.log(1-ph))
                gate_ents.append(ge)
                joint_ents.append(float(joint_ent[j]))
                dec_besttgt.append(float(best_tgt[j]) if int(n_reach[j]) > 0 else np.nan)

    isl = np.asarray(dec_islaunch, bool)
    adv = np.asarray(dec_adv, np.float64)
    pfire = np.asarray(dec_pfire, np.float64)
    besttgt = np.asarray(dec_besttgt, np.float64)
    tnl = np.asarray(turn_nlaunch, np.int64)
    tadv = np.asarray(turn_adv, np.float64)

    print("\n" + "=" * 70)
    print(f"decisions={n_dec}  fire_rate={n_fire/max(1,n_dec):.3f}  "
          f"mean P_fire={pfire.mean():.3f}")
    print(f"entropy  joint(HOLD+targets)={np.mean(joint_ents):.3f}  "
          f"gate-marginal(HOLD vs fire)={np.mean(gate_ents):.3f} nats")

    print("\n[R-vs-E] per-turn advantage by launch count (advantage is per-turn):")
    print(f"  {'launches':>9} {'turns':>7} {'mean_adv':>10}")
    for lo, hi, lab in [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 10**9, "3+")]:
        m = (tnl >= lo) & (tnl <= hi)
        if m.any():
            print(f"  {lab:>9} {int(m.sum()):>7} {tadv[m].mean():>10.4f}")
    print(f"  corr(launch_count, turn_adv) = {_corr(tnl, tadv):+.3f}")

    print("\n[per-decision] advantage by launch vs HOLD (shared turn adv):")
    if isl.any():
        print(f"  launch decisions: n={int(isl.sum())}  mean_adv={adv[isl].mean():+.4f}")
    if (~isl).any():
        print(f"  HOLD   decisions: n={int((~isl).sum())}  mean_adv={adv[~isl].mean():+.4f}")

    print("\n[gate discrimination] does P(fire) rise with best-target quality?")
    ok = ~np.isnan(besttgt)
    c = _corr(pfire[ok], besttgt[ok])
    print(f"  corr(P_fire, best_target_logit) = {c:+.3f}  (n={int(ok.sum())})")
    if ok.sum() > 8:
        qs = np.quantile(besttgt[ok], [0, .25, .5, .75, 1.0])
        bt = besttgt[ok]; pf = pfire[ok]
        print(f"  {'opportunity quartile':>22} {'mean P_fire':>12}")
        for i, lab in enumerate(["Q1 (worst)", "Q2", "Q3", "Q4 (best)"]):
            m = (bt >= qs[i]) & (bt <= qs[i+1])
            if m.any():
                print(f"  {lab:>22} {pf[m].mean():>12.3f}")

    # verdict — lead with the CLEAN discriminator (per-turn corr). The per-decision
    # launch-vs-HOLD gap is confounded (decisions in a turn share that turn's adv),
    # so it is reported as secondary only.
    corr_te = _corr(tnl, tadv)
    adv_gap = (adv[isl].mean() - adv[~isl].mean()) if (isl.any() and (~isl).any()) else float("nan")
    print("\n" + "=" * 70)
    if np.isnan(corr_te):
        rv = "INCONCLUSIVE: insufficient signal; increase --games."
    elif corr_te > 0.07:
        rv = ("E (exploration collapse): turns with MORE launches come out "
              "better-than-expected -> the policy under-exploits firing. "
              "Fix = gate-marginal entropy bonus.")
    elif corr_te < -0.02:
        rv = ("R (reward-equilibrium / correct restraint): firing is advantage-"
              "neutral-to-negative -> no gradient to fire more; the gate is fine. "
              "Fix = opponent/reward (PFSP), then re-measure.")
    else:
        rv = ("AMBIGUOUS (leans R): per-turn firing is ~advantage-neutral. No clear "
              "under-exploitation; PFSP first, re-measure before touching the head.")
    print(f"ROOT CAUSE: {rv}")
    print(f"  [primary] corr(launch_count, turn_adv) = {corr_te:+.3f}")
    print(f"  [secondary, confounded] launch-HOLD adv gap = {adv_gap:+.4f}")
    disc = ("WEAK -> gate is not a useful predictor (P_fire ~flat vs opportunity); "
            "confirms 'not useful as predictor'." if (np.isnan(c) or c < 0.2)
            else "OK -> gate fires more when a better target exists.")
    print(f"GATE DISCRIMINATION: {disc}")


if __name__ == "__main__":
    main()
