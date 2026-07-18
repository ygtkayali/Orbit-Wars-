"""Step-4: per-planet full-NN PPO, warm-started from the BC clone.

The policy IS `ArenaPerPlanetBC` (no reranking) — at init, sampling it is the
validated BC clone, so unlike the residual stack there is no zero-init parity
trick: BC0 itself is the parity baseline. Training is self-play only (mirror +
snapshot league); the covariate-shift guard is an annealed KL to the FROZEN BC0
(the warm-start analog of the residual stack's KL-to-script).

Consistency chain (unchanged from the validated recipe): Φ0 PBRS shaped reward
(pp_rollout) <=> shaped-value critic (pp_critic.pt warm start) <=> shaped GAE.
Terminal anchor is the real engine ±1; truncated episodes bootstrap from the
critic. The turn's composite action is the set of per-planet {HOLD|target}+amount
decisions; its log-prob is their sum.

Run:  python -m prod_rl.train_pp_ppo --bc prod_bc/checkpoints/arena_bc_final_boss.pt \
          --critic prod_rl/checkpoints/pp_critic.pt --arena --players 2
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from prod_rl.constants import (GAE_LAMBDA, GAMMA, KL_BETA_END, KL_BETA_START,
                               PPO_CLIP, PPO_MAX_TURNS)
from prod_rl.critic import ShapedCritic
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_rl.archive.residual.train_ppo import _pad_critic_rows, episode_gae
from prod_rl.pp_rollout import collect_pp_league
from prod_rl.scripted_opp import load_scripted
from prod_rl.pp_eval import eval_vs, eval_vs_prodhigh
from torch.nn import functional as F


def _fmt_stage(stage):
    """Compact one-line stage deltas vs prod_high (learner − mean opponent): ship lead
    at each stage turn (opening passivity shows as ship@15/40 < 0), planet/prod lead at
    the opening marker (40), and mean ship advantage while live. Readable per-eval, not
    per-game."""
    def sgn(v):
        return f"{v:+.1f}"
    sh = stage["ship"]
    ship = "/".join(sgn(sh[t]) for t in sorted(sh))
    turns = "/".join(str(t) for t in sorted(sh))
    o = 40 if 40 in stage["planet"] else sorted(stage["planet"])[0]
    return (f"stageΔvsPH ship@{turns}={ship} "
            f"plan@{o}={sgn(stage['planet'][o])} prod@{o}={sgn(stage['prod'][o])} "
            f"accShip={sgn(stage['acc'])}")


# --------------------- per-planet differentiable recompute -------------------

def _pp_decision_stats(model, bc0, recs, temperature, separated=False):
    """Vectorized recompute of the per-decision (new_logp, entropy, KL-to-BC0, k)
    for a minibatch of PPDecisions. Mirrors the collection-time decode, padded.

    `separated`: factor the policy as an independent fire/HOLD gate
    (P(fire)=sigmoid(-hold), no temperature) x target softmax(tl/temp) — matching
    the separated decode — and return the gate's binary entropy separately so the
    loss can apply a gate-specific exploration bonus."""
    device = next(model.parameters()).device
    M = len(recs)
    Pmax = max(r.planets.shape[0] for r in recs)
    Fmax = max(r.fleets.shape[0] for r in recs)
    DP = recs[0].planets.shape[-1]; DF = recs[0].fleets.shape[-1]
    DG = recs[0].glob.shape[-1]; DE = recs[0].edges.shape[-1]
    planets = torch.zeros(M, Pmax, DP, device=device)
    pmask = torch.zeros(M, Pmax, dtype=torch.bool, device=device)
    fleets = torch.zeros(M, Fmax, DF, device=device)
    fmask = torch.zeros(M, Fmax, dtype=torch.bool, device=device)
    glob = torch.zeros(M, DG, device=device)
    edges = torch.zeros(M, Pmax, Pmax, DE, device=device)
    o_b = []; o_src = []; choice = []; amount = []; reach_rows = []
    k = torch.zeros(M, device=device)
    for m, r in enumerate(recs):
        P = r.planets.shape[0]; Ff = r.fleets.shape[0]
        planets[m, :P] = r.planets.to(device); pmask[m, :P] = r.planet_mask.to(device)
        fleets[m, :Ff] = r.fleets.to(device); fmask[m, :Ff] = r.fleet_mask.to(device)
        glob[m] = r.glob.to(device); edges[m, :P, :P] = r.edges.to(device)
        kk = int(r.o_src.numel()); k[m] = kk
        o_b.append(torch.full((kk,), m, dtype=torch.long, device=device))
        o_src.append(r.o_src.to(device))
        choice.append(r.choice.to(device)); amount.append(r.amount.to(device))
        rp = torch.zeros(kk, Pmax, dtype=torch.bool, device=device)
        rp[:, :P] = r.reach.to(device); reach_rows.append(rp)
    o_b = torch.cat(o_b); o_src = torch.cat(o_src)
    choice = torch.cat(choice); amount = torch.cat(amount)
    reach = torch.cat(reach_rows, 0)                      # [L,Pmax]
    L = o_b.shape[0]

    def choice_logp(mm):
        emb, ctx = mm.encode(planets, pmask, fleets, fmask, glob, edges)
        hold = mm.hold_logits_batched(emb, ctx, o_b, o_src)
        tl = mm.target_logits_batched(emb, ctx, edges, o_b, o_src)
        tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
        combined = torch.cat([hold.unsqueeze(1), tl], dim=1) / temperature
        return emb, ctx, torch.log_softmax(combined, dim=1)

    launched = choice > 0
    gate_ent_row = torch.zeros(L, device=device)
    if separated:
        # gate (fire/HOLD) as an independent Bernoulli, NO temperature (matches decode)
        emb, ctx = model.encode(planets, pmask, fleets, fmask, glob, edges)
        hold = model.hold_logits_batched(emb, ctx, o_b, o_src)         # [L]
        fire_logit = -hold
        pf = torch.sigmoid(fire_logit)
        clp = torch.where(launched, F.logsigmoid(fire_logit), F.logsigmoid(-fire_logit))
        gate_ent = -(pf * torch.log(pf.clamp_min(1e-9))
                     + (1 - pf) * torch.log((1 - pf).clamp_min(1e-9)))
        with torch.no_grad():
            hold0 = bc0.hold_logits_batched(emb.detach(), ctx.detach(), o_b, o_src)
            pf0 = torch.sigmoid(-hold0)
        kl_row = (pf * (torch.log(pf.clamp_min(1e-9)) - torch.log(pf0.clamp_min(1e-9)))
                  + (1 - pf) * (torch.log((1 - pf).clamp_min(1e-9))
                                - torch.log((1 - pf0).clamp_min(1e-9))))
        # gate exploration bonus only where a target is actually reachable
        has_tgt = reach.any(dim=1)
        gate_ent_row = gate_ent * has_tgt.float()
        # target softmax(tl/temp) on fired rows only
        tgt_lp = torch.zeros(L, device=device)
        tgt_ent = torch.zeros(L, device=device)
        tgt_kl = torch.zeros(L, device=device)
        if bool(launched.any()):
            tl = model.target_logits_batched(emb, ctx, edges, o_b, o_src)
            tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
            tlp = torch.log_softmax(tl[launched] / temperature, dim=1)
            chosen = (choice[launched] - 1)
            tgt_lp[launched] = tlp.gather(1, chosen.unsqueeze(1)).squeeze(1)
            pt = tlp.exp()
            tgt_ent[launched] = -(pt * tlp).sum(1)
            with torch.no_grad():
                tl0 = bc0.target_logits_batched(emb.detach(), ctx.detach(), edges, o_b, o_src)
                tl0 = torch.where(reach, tl0, torch.full_like(tl0, -1e9))
                tlp0 = torch.log_softmax(tl0[launched] / temperature, dim=1)
            tgt_kl[launched] = (pt * (tlp - tlp0)).sum(1)
        clp = clp + tgt_lp
        ent_row = gate_ent_row + tgt_ent
        kl_row = kl_row + tgt_kl
    else:
        emb, ctx, logp = choice_logp(model)
        clp = logp.gather(1, choice.unsqueeze(1)).squeeze(1)
        p = logp.exp()
        ent_row = -(p * logp).sum(1)                      # masked rows ~0
        with torch.no_grad():
            _, _, logp0 = choice_logp(bc0)
        kl_row = (p * (logp - logp0)).sum(1)

    amt_lp = torch.zeros(L, device=device)
    amt_ent = torch.zeros(L, device=device)
    amt_kl = torch.zeros(L, device=device)
    if bool(launched.any()):
        lb, ls, lt = o_b[launched], o_src[launched], (choice[launched] - 1)
        al = model.amount_logits_batched(emb, ctx, edges, lb, ls, lt)
        alp = torch.log_softmax(al, dim=1)
        amt_lp[launched] = alp.gather(1, amount[launched].unsqueeze(1)).squeeze(1)
        pa = alp.exp()
        amt_ent[launched] = -(pa * alp).sum(1)
        with torch.no_grad():
            al0 = bc0.amount_logits_batched(emb.detach(), ctx.detach(), edges, lb, ls, lt)
            alp0 = torch.log_softmax(al0, dim=1)
        amt_kl[launched] = (pa * (alp - alp0)).sum(1)

    row_lp = clp + amt_lp
    new_logp = torch.zeros(M, device=device).index_add(0, o_b, row_lp)
    entropy = torch.zeros(M, device=device).index_add(0, o_b, ent_row + amt_ent)
    kl = torch.zeros(M, device=device).index_add(0, o_b, kl_row + amt_kl)
    gate_entropy = torch.zeros(M, device=device).index_add(0, o_b, gate_ent_row)
    return {"logprob": new_logp, "entropy": entropy, "kl": kl, "k": k,
            "gate_entropy": gate_entropy}


# ------------------------------- PPO update ----------------------------------

def ppo_update(model, bc0, critic, opt_pi, opt_v, episodes, *, temperature,
               kl_beta, ent_coef, epochs, minibatch, value_epochs, target_kl=0.03,
               separated=False, gate_ent_coef=0.0):
    items = []; vrows = []; vrets = []
    for ep in episodes:
        if not ep.decisions:
            continue
        _v, adv, lam_ret = episode_gae(ep, critic)
        for d in ep.decisions:
            items.append((d, adv[d.turn], d.old_logp))
        vrows.extend(ep.critic_rows); vrets.append(lam_ret)
    metrics = {"policy_loss": 0.0, "entropy": 0.0, "gate_entropy": 0.0, "kl_bc0": 0.0,
               "approx_kl": 0.0, "clip_frac": 0.0, "early_stop": False, "records": len(items)}
    if not items:
        return metrics
    vrets = np.concatenate(vrets).astype(np.float32)
    advs = np.asarray([a for _, a, _ in items], dtype=np.float64)
    adv_std = float(advs.std())
    advs = (advs - advs.mean()) / (adv_std + 1e-8)

    rng = np.random.default_rng(0)
    n_steps = 0; stop = False
    for _ in range(epochs):
        if stop:
            break
        order = rng.permutation(len(items))
        for start in range(0, len(order), minibatch):
            idx = order[start:start + minibatch]
            recs = [items[i][0] for i in idx]
            st = _pp_decision_stats(model, bc0, recs, temperature, separated=separated)
            old_lp = torch.as_tensor([items[i][2] for i in idx],
                                     dtype=st["logprob"].dtype, device=st["logprob"].device)
            adv_t = torch.as_tensor(advs[idx], dtype=st["logprob"].dtype,
                                    device=st["logprob"].device)
            ratio = torch.exp(st["logprob"] - old_lp)
            surr = torch.min(ratio * adv_t,
                             ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP) * adv_t)
            kdiv = st["k"].clamp(min=1.0)
            loss = (-surr + kl_beta * st["kl"] / kdiv
                    - ent_coef * st["entropy"] / kdiv
                    - gate_ent_coef * st["gate_entropy"] / kdiv).mean()
            opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_pi.step()
            n_steps += 1
            metrics["policy_loss"] += float(loss.detach())
            metrics["entropy"] += float((st["entropy"].detach() / kdiv).mean())
            metrics["gate_entropy"] += float((st["gate_entropy"].detach() / kdiv).mean())
            metrics["kl_bc0"] += float((st["kl"].detach() / kdiv).mean())
            approx_kl = float((old_lp - st["logprob"].detach()).mean())
            metrics["approx_kl"] = approx_kl
            metrics["clip_frac"] += float((ratio.detach() - 1.0).abs().gt(PPO_CLIP).float().mean())
            if approx_kl > target_kl:
                metrics["early_stop"] = True; stop = True; break
    for key in ("policy_loss", "entropy", "gate_entropy", "kl_bc0", "clip_frac"):
        metrics[key] /= max(1, n_steps)
    metrics["adv_std"] = adv_std

    # critic on shaped lambda-returns
    device = next(critic.parameters()).device
    planets, mask, glob = _pad_critic_rows(vrows, device=device)
    rets_t = torch.as_tensor(vrets, device=device)
    n = rets_t.shape[0]
    critic.train(); vloss = float("nan")
    for _ in range(value_epochs):
        vorder = rng.permutation(n)
        for s in range(0, n, 256):
            bi = torch.as_tensor(vorder[s:s + 256], device=device)
            v = critic(planets[bi], mask[bi], glob[bi])
            vl = F.mse_loss(v, rets_t[bi])
            opt_v.zero_grad(set_to_none=True); vl.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_v.step()
            vloss = float(vl.detach())
    critic.eval()
    with torch.no_grad():
        preds = critic(planets, mask, glob).detach().cpu().numpy()
    var = float(np.var(vrets))
    metrics["value_loss"] = vloss
    metrics["ev"] = float(1.0 - np.var(vrets - preds) / var) if var > 0 else float("nan")
    return metrics


# ------------------------------- opponents -----------------------------------

class SnapshotPool:
    """FIFO of frozen learner state_dicts (cpu). Sampling returns a league spec:
    mirror (current learner) with prob `mirror_p`, else a past snapshot chosen by
    PFSP — snapshots the learner currently LOSES to are sampled more, so training
    concentrates on what beats it instead of a uniform (mostly-already-won) pool.

    `win[i]` is an EMA of the learner's win-prob vs snapshot i (init 0.5, updated
    from realized game outcomes via `update`); sampling weight is (1-win)^pfsp_pow.
    pfsp_pow=0 recovers the old uniform sampling."""

    def __init__(self, maxlen=10, mirror_p=0.5, seed=0, pfsp_pow=2.0, pfsp_ema=0.1):
        self.snaps: list[dict] = []
        self.win: list[float] = []          # parallel to snaps: EMA learner win-prob
        self.maxlen = maxlen
        self.mirror_p = mirror_p
        self.pfsp_pow = pfsp_pow
        self.pfsp_ema = pfsp_ema
        self.rng = np.random.default_rng(seed)

    def add(self, model):
        self.snaps.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        self.win.append(0.5)                # unknown -> mid (moderate PFSP weight)
        if len(self.snaps) > self.maxlen:
            self.snaps.pop(0); self.win.pop(0)

    def _weights(self):
        w = np.array([(1.0 - p) ** self.pfsp_pow for p in self.win]) + 1e-3
        return w / w.sum()

    def sample_spec(self):
        """Returns (spec, idx): spec is the collector format
        ('self',None)/('snapshot',state_dict); idx is the snapshot index for
        outcome attribution (-1 for mirror/self)."""
        if not self.snaps or self.rng.random() < self.mirror_p:
            return ("self", None), -1
        idx = int(self.rng.choice(len(self.snaps), p=self._weights()))
        return ("snapshot", self.snaps[idx]), idx

    def update(self, idx, learner_won):
        """EMA-update the learner's win-prob vs snapshot `idx` from one outcome."""
        if 0 <= idx < len(self.win):
            self.win[idx] = (1.0 - self.pfsp_ema) * self.win[idx] + self.pfsp_ema * float(learner_won)


# --------------------------------- main --------------------------------------

def main():
    ap = argparse.ArgumentParser(description="per-planet full-NN PPO (self-play)")
    ap.add_argument("--bc", default="prod_bc/checkpoints/arena_bc_final_boss.pt")
    ap.add_argument("--critic", default="prod_rl/checkpoints/pp_critic.pt")
    ap.add_argument("--resume-fresh-critic", action="store_true",
                    help="on --resume, KEEP the critic loaded from --critic instead of the "
                         "resumed checkpoint's critic. Use to swap a 2p critic for a "
                         "mixed-A / 4p critic when continuing a run at --players 4.")
    ap.add_argument("--kl-anchor-resume", action="store_true",
                    help="on --resume, re-base the KL anchor (bc0) to the RESUMED policy "
                         "instead of the original --bc. klBC0 then starts ~0 and PPO "
                         "explores FROM the resume point rather than being pulled back to a "
                         "now-stale BC (use once the resumed model is a good base). The "
                         "selection overfit-tripwire (frozen BC eval) stays the original BC.")
    ap.add_argument("--out", default="prod_rl/checkpoints")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=32, help="games per iter")
    ap.add_argument("--players", type=int, default=2, choices=(2, 4))
    ap.add_argument("--mix-4p-ratio", type=float, default=0.0,
                    help="if >0, collect this fraction of EACH iter's games at 4p and the "
                         "rest at 2p, training ONE policy on both seat counts (no forgetting). "
                         "0 = single --players regime. --players is ignored when mixing. "
                         "Needs a mixed-A critic (--critic).")
    ap.add_argument("--tau", type=float, default=0.7, help="sample/train temperature")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=64)
    ap.add_argument("--max-turns", type=int, default=PPO_MAX_TURNS,
                    help="hard cap on rollout length; undecided games are adjudicated "
                         "by their Φ0 leader at the cap (decisive, not truncated). Lower "
                         "(e.g. 200) to shorten games for a fast validation run.")
    ap.add_argument("--target-kl", type=float, default=0.03,
                    help="PPO early-stop KL per iter. Higher (e.g. 0.06) = bigger steps "
                         "per iter -> fewer iters to a verdict, slightly noisier.")
    ap.add_argument("--value-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=1e-3)
    ap.add_argument("--kl-anneal-iters", type=int, default=40)
    # KL anchor = EMA TARGET NETWORK (change #1, Polyak). The anchor (bc0) smoothly
    # trails the CURRENT policy each iter: theta_anchor <- (1-tau)*theta_anchor +
    # tau*theta. Standard target-net / trust-region reference — NO selection, so it
    # always moves with the policy, can never pin to a fossil, and needs no maximin/
    # snap gate. Starts at the BC warm-start (anti-forgetting early), then tracks the
    # recent policy. tau=0 freezes it at BC0 (the classic frozen anchor).
    ap.add_argument("--teacher-ema-tau", type=float, default=0.05,
                    help="Polyak rate for the KL anchor's EMA of the policy. Higher = "
                         "anchor tracks the current policy more closely (moves freely, "
                         "weaker leash); lower = staler reference (stronger leash). "
                         "0 = frozen BC0.")
    # Non-PBRS exploration shaping (change #3). Default OFF (0.0). When >0, a dense
    # capture/production reward (constants.SHAPE_W_*) is added during rollout and
    # linearly annealed to 0 over --shape-anneal-iters, then the objective is the
    # sparse ±1 terminal again.
    ap.add_argument("--shape-coef", type=float, default=0.0,
                    help="non-PBRS capture/production shaping weight (0 = OFF).")
    ap.add_argument("--shape-anneal-iters", type=int, default=20,
                    help="iters over which --shape-coef decays linearly to 0.")
    ap.add_argument("--gate-ent-coef", type=float, default=0.02,
                    help="separated warm-start only: entropy bonus on the fire/HOLD "
                         "gate marginal (exploration on whether-to-fire, independent "
                         "of target). Ignored for folded BC.")
    ap.add_argument("--mirror-p", type=float, default=0.5)
    ap.add_argument("--pool-size", type=int, default=10)
    # Route A: rule-based (Agents/) opponents in the pool via the arena<->obs bridge. On a
    # NON-mirror draw, with prob --scripted-p the opponent becomes a random one of these
    # agents (run through inject_scripted). The diverse real-opponent field self-play lacked;
    # the engine re-validates every launch so loose agent moves are safe.
    ap.add_argument("--scripted-opponents", default="",
                    help="comma-separated rule-based agent .py paths (Agents/agents/...) "
                         "run as opponents via the bridge.")
    ap.add_argument("--scripted-p", type=float, default=0.0,
                    help="P(a non-mirror opponent draw becomes a random scripted agent).")
    # PFSP: sample past snapshots by hardness (1-learner_winprob)^pow instead of
    # uniform, so the learner trains against what currently beats it. pow=0 -> uniform.
    ap.add_argument("--pfsp-pow", type=float, default=2.0)
    ap.add_argument("--pfsp-ema", type=float, default=0.1)
    ap.add_argument("--extra-opponents", default="",
                    help="comma-separated checkpoint paths (e.g. exploiters from "
                         "train_pp_exploiter) seeded into the snapshot pool at startup. "
                         "The fold-back step: resume the main with the found exploit in "
                         "its pool so PFSP makes it learn to close that hole.")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-seeds", type=int, default=32)
    ap.add_argument("--eval-snaps", type=int, default=2,
                    help="number of most-recent pool snapshots in the snap_min MONITOR "
                         "(printed drift/specialization gauge; NOT a selection gate). "
                         "0 = prod_high + frozen-BC legs only.")
    ap.add_argument("--best-noise-tol", type=float, default=0.03,
                    help="best.pt is a NOISE-TOLERANT deployment pointer: save it when the "
                         "static maximin is within this of the running max, so a noisy "
                         "near-tie (e.g. 0.74 vs a luckier 0.76 at n=50) still advances it "
                         "to the latest checkpoint instead of being rejected. Decoupled "
                         "from the EMA teacher; every eval is also kept in its it{NNN}/ folder.")
    ap.add_argument("--eval-players", type=int, default=0, choices=(0, 2, 4),
                    help="player count for ALL selection-eval legs (prod_high, frozen "
                         "BC, snapshots); 0 = same as --players. Set 2 to benchmark a 4p "
                         "TRAINING run on 2p (the transfer test: does 4p-as-teacher hold "
                         "up on the known 2p yardstick?). Keeping every leg on the same "
                         "player count puts them on a common baseline for the maximin.")
    ap.add_argument("--eval-mix", action="store_true",
                    help="run the selection maximin at BOTH 2p and 4p and select on the MIN "
                         "across regimes (a unified model must not neglect either seat "
                         "count). Auto-on when --mix-4p-ratio>0. Overrides --eval-players. "
                         "NOTE the 4p baseline is 0.25 vs 2p's 0.50, so the cross-regime min "
                         "usually tracks 4p — watch the per-regime parts to protect 2p.")
    ap.add_argument("--eval-max-turns", type=int, default=499,
                    help="turn cap for the prod_high/snapshot eval games. Eval is a "
                         "MONITOR (Φ0-leader adjudicates undecided games), so a lower "
                         "cap (e.g. 250) roughly halves the heavy full-planner eval "
                         "cost. Default 499 = prior behavior.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "pp_ppo_log.jsonl")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(4)
    else:
        # A100 tensor-core matmuls for the batched rollout/update (free ~1.5-2x).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ck = torch.load(args.bc, weights_only=False, map_location=device)
    mk = dict(hidden=ck["hidden"], arch=ck["arch"], n_layers=ck["n_layers"],
              n_heads=ck["n_heads"], hm=ck["hm"])
    separated = bool(ck.get("separated", False))   # auto-detect: separated BC -> separated PPO
    print(f"[pp-ppo] BC warm-start separated={separated} "
          f"(gate_ent_coef={args.gate_ent_coef if separated else 0.0})", flush=True)
    model = ArenaPerPlanetBC(**mk).to(device); model.load_state_dict(ck["model"])
    bc0 = ArenaPerPlanetBC(**mk).to(device).eval()
    bc0.load_state_dict(ck["model"])
    for pm in bc0.parameters():
        pm.requires_grad_(False)
    # Frozen warm-start clone for the SELECTION eval (distinct from bc0, which the
    # rolling teacher re-targets). The learner starts AS this, so vs-BC begins at
    # ~0.5 and only rises if the policy genuinely improves -> it is a tripwire for
    # prod_high-overfitting that the prod_high leg alone hides.
    bc_eval_state = {k: v.detach().cpu().clone() for k, v in ck["model"].items()}

    critic = ShapedCritic().to(device)
    critic.load_state_dict(torch.load(args.critic, map_location=device,
                                      weights_only=False)["state_dict"])
    opt_pi = torch.optim.Adam(model.parameters(), lr=args.lr)
    opt_v = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-2)
    pool = SnapshotPool(maxlen=args.pool_size, mirror_p=args.mirror_p, seed=args.seed,
                        pfsp_pow=args.pfsp_pow, pfsp_ema=args.pfsp_ema)
    rng = np.random.default_rng(args.seed)
    horizon = ck["horizon"]

    # Route A: load rule-based opponents (Agents/) + a sampler that, on a non-mirror draw,
    # swaps in a random scripted agent with prob --scripted-p (idx -1: not a pool member).
    scripted_agents = [load_scripted(p) for p in
                       [s.strip() for s in args.scripted_opponents.split(",") if s.strip()]]
    scripted_rng = np.random.default_rng(args.seed + 17)
    if scripted_agents:
        print(f"[pp-ppo] {len(scripted_agents)} scripted opponents in pool "
              f"(scripted_p={args.scripted_p})", flush=True)

    def maybe_scripted(spec, idx):
        if (scripted_agents and spec[0] != "self"
                and scripted_rng.random() < args.scripted_p):
            ag = scripted_agents[int(scripted_rng.integers(len(scripted_agents)))]
            return ("scripted", ag), -1
        return spec, idx

    start_iter = 0
    if args.resume:
        blob = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        if not args.resume_fresh_critic:
            critic.load_state_dict(blob["critic"])   # else keep the --critic loaded above
        if args.kl_anchor_resume:
            # Re-base the KL anchor onto the resumed policy: klBC0 starts ~0 so PPO
            # explores FROM here instead of being dragged back to the (now-stale) BC.
            # bc_eval_state (selection tripwire) deliberately stays the original BC.
            bc0.load_state_dict(blob["model"])
        # Restore optimizer momentum so the first post-resume iter doesn't take a cold-Adam
        # jolt. Guarded: legacy checkpoints (pre opt-save) lack these -> start cold (the one
        # unavoidable warm-up). opt_v is skipped under --resume-fresh-critic: its state is
        # for the OLD critic and would misapply to the swapped-in one.
        if "opt_pi" in blob:
            opt_pi.load_state_dict(blob["opt_pi"])
        if "opt_v" in blob and not args.resume_fresh_critic:
            opt_v.load_state_dict(blob["opt_v"])
        pool.snaps = [{k: v.cpu() for k, v in s.items()} for s in blob.get("pool", [])]
        pool.win = list(blob.get("pool_win", [0.5] * len(pool.snaps)))  # PFSP stats (default mid)
        start_iter = blob.get("iter", 0) + 1

    # Fold-back (#3): seed found exploiters into the pool as frozen opponents. PFSP
    # (init win 0.5 -> high weight if the learner keeps losing to them) then makes the
    # main train against exactly the holes the exploiter found.
    # extra_tracked: (label, state_dict_obj) for each seeded exploiter, kept by OBJECT
    # IDENTITY so the per-iter win-rate readout survives FIFO reindexing/eviction
    # (pool indices shift as self-play snapshots are added/popped; the object does not).
    extra_tracked = []
    for p in [s.strip() for s in args.extra_opponents.split(",") if s.strip()]:
        blob = torch.load(p, map_location="cpu", weights_only=False)
        st = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        sd = {k: v.detach().cpu().clone() for k, v in st.items()}
        pool.snaps.append(sd)
        pool.win.append(0.5)
        extra_tracked.append((os.path.basename(p), sd))
        print(f"[pp-ppo] seeded exploiter into pool: {p}", flush=True)

    eval_seeds = [900_000 + i for i in range(args.eval_seeds)]
    eval_players = args.eval_players or args.players   # 0 -> match training players
    # Dual-regime selection: a unified (mixed) model must be scored at BOTH seat counts,
    # else `best` is picked on one regime while the other silently regresses (exactly the
    # curated64 failure). eval_ap = the seat counts the maximin is taken over.
    eval_ap = (2, 4) if (args.eval_mix or args.mix_4p_ratio > 0.0) else (eval_players,)
    print(f"[pp-ppo] device={device} players={args.players} eval_players={list(eval_ap)} "
          f"tau={args.tau} arch={mk['arch']} hidden={mk['hidden']}", flush=True)

    def _selection_eval_at(players):
        """MAXIMIN over the STATIONARY references at ONE seat count:
        min(prod_high, frozen-BC), both at `players` (common baseline).
          - prod_high: reliable static benchmark,
          - frozen BC: human-field proxy + overfit tripwire (starts ~0.5, only rises
            on genuine improvement -> alone forbids a prod_high-specialist).
        The snapshot leg is a MONITOR only, NOT in the score: a snapshot is a near-copy
        of the recent learner, so learner-vs-snapshot is pinned at ~0.5 by construction
        (you cannot dominate yourself a few iters ago). Folding it into the maximin
        clamped the score to that ~0.5 floor and `best` never advanced -> good
        prod_high/bc checkpoints were discarded. It stays reported for drift/regression
        watching. Returns (score, parts dict incl. snap monitor, prod_high detail)."""
        wr_ph, dph = eval_vs_prodhigh(model, eval_seeds, players=players,
                                      horizon=horizon, device=device, temperature=args.tau,
                                      separated=separated, max_turns=args.eval_max_turns,
                                      collect_stats=True)
        stage = dph.pop("stage", None)            # pulled out so {dph} stays a one-liner
        wr_bc, _ = eval_vs(model, bc_eval_state, mk, eval_seeds, players=players,
                           horizon=horizon, device=device, temperature=args.tau,
                           separated=separated, max_turns=args.eval_max_turns)
        score = min(wr_ph, wr_bc)                 # stationary refs only
        parts = {"prod_high": wr_ph, "bc": wr_bc}
        if args.eval_snaps > 0 and pool.snaps:
            snap_wrs = [eval_vs(model, s, mk, eval_seeds, players=players,
                                horizon=horizon, device=device, temperature=args.tau,
                                separated=separated, max_turns=args.eval_max_turns)[0]
                        for s in pool.snaps[-args.eval_snaps:]]
            parts["snap_min(mon)"] = min(snap_wrs)   # MONITOR ONLY — excluded from score
        return score, parts, dph, stage

    def _selection_eval():
        """Single regime -> _selection_eval_at. Mixed -> maximin ACROSS regimes: score is
        the MIN of each regime's maximin, so `best` favours the model whose WEAKEST seat
        count is strongest. parts keeps a top-level 'prod_high' (the first regime's — the
        checkpoint label) plus a per-regime '{p}p' score and '{p}p:*' breakdown. NOTE the
        4p baseline is 0.25 vs 2p's 0.50, so the cross-regime min usually tracks 4p — read
        the per-regime parts to confirm 2p isn't drifting down."""
        if len(eval_ap) == 1:
            return _selection_eval_at(eval_ap[0])
        res = [(p, *_selection_eval_at(p)) for p in eval_ap]   # (p, score, parts, dph, stage)
        score = min(r[1] for r in res)
        parts = {"prod_high": res[0][2]["prod_high"]}          # representative checkpoint label
        for p, sc, pr, _d, _s in res:
            parts[f"{p}p"] = sc
            for k, v in pr.items():
                parts[f"{p}p:{k}"] = v
        return score, parts, res[0][3], res[0][4]              # dph/stage from the first regime

    score0, parts0, dph0, stage0 = _selection_eval()
    print(f"[pp-ppo] init selection eval [maximin={score0:.3f}] "
          f"{' '.join(f'{k}={v:.3f}' for k, v in parts0.items())} {dph0}", flush=True)
    if stage0:
        print(f"[pp-ppo]   {_fmt_stage(stage0)}", flush=True)

    def _atomic_save(obj, name):
        # write to <name>.tmp then os.replace -> the rename is atomic on the Kaggle
        # filesystem, so a download taken mid-save never sees a half-written file.
        # `name` may include a subfolder (e.g. it034/pp_ppo.pt) — mkdir its parent.
        path = os.path.join(args.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _ckpt(it_, wr):
        # opt_pi/opt_v are saved so --resume continues with intact Adam momentum (no
        # cold-start jolt on the first post-resume iter).
        return {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "critic": {k: v.detach().cpu() for k, v in critic.state_dict().items()},
                "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(),
                "iter": it_, "eval_vs_prodhigh": wr, "model_kwargs": mk,
                "horizon": horizon, "pool": pool.snaps, "pool_win": pool.win,
                "args": vars(args)}

    # `best` = the running max static maximin; best.pt is a noise-tolerant pointer to it
    # (see the eval block). The KL anchor (bc0) is a separate EMA target network updated
    # every iter — it is NOT tied to `best`. Init best.pt = the BC warm-start baseline.
    best = score0
    _atomic_save(_ckpt(start_iter - 1, parts0["prod_high"]), "pp_ppo_best.pt")
    print(f"[pp-ppo] saved initial best (maximin={score0:.3f}, "
          f"prod_high={parts0['prod_high']:.3f}) -> {args.out}", flush=True)

    for it in range(start_iter, args.iters):
        frac = min(1.0, it / max(1, args.kl_anneal_iters))
        kl_beta = KL_BETA_START + frac * (KL_BETA_END - KL_BETA_START)
        # Non-PBRS shaping coef (#3), annealed linearly to 0.
        shape_now = (args.shape_coef * max(0.0, 1.0 - it / max(1, args.shape_anneal_iters))
                     if args.shape_coef > 0.0 else 0.0)
        t0 = time.time()

        def _collect(A, n_games):
            """One homogeneous batch of n_games at seat-count A -> (episodes, seed->idx).
            The batched engine is single-player-count, so mixed-regime runs two of these."""
            sds = [int(rng.integers(1, 2**31 - 1)) for _ in range(n_games)]
            controlled = [e % A for e in range(n_games)]
            sampled = [[maybe_scripted(*pool.sample_spec()) for _ in range(A - 1)]
                       for _ in range(n_games)]
            specs = [[spec for (spec, _) in row] for row in sampled]
            s2i = {sds[b]: [idx for (_, idx) in sampled[b]] for b in range(n_games)}
            g = torch.Generator(device=device).manual_seed(int(rng.integers(1, 2**31 - 1)))
            ep = collect_pp_league(model, sds, specs, controlled, players=A,
                                   temperature=args.tau, max_turns=args.max_turns,
                                   generator=g, device=device, model_kwargs=mk,
                                   separated=separated, shape_coef=shape_now)
            return ep, s2i

        if args.mix_4p_ratio > 0.0:
            # Mixed-regime: train ONE policy on both seat counts so neither is forgotten.
            # Split each iter's games into a 2p and a 4p batch, merge for one PPO update.
            n4 = int(round(args.episodes * args.mix_4p_ratio))
            n2 = args.episodes - n4
            eps, seed_to_idx = [], {}
            for A, n in ((2, n2), (4, n4)):
                if n <= 0:
                    continue
                ep, s2i = _collect(A, n)
                eps += ep
                seed_to_idx.update(s2i)
        else:
            eps, seed_to_idx = _collect(args.players, args.episodes)
        collect_s = time.time() - t0

        # PFSP feedback: attribute each terminal game's outcome to the snapshot(s)
        # it faced (seed-match, since episodes are lane-ordered not spec-ordered).
        for e in eps:
            if not e.terminal:
                continue
            won = e.terminal_reward > 0
            for idx in seed_to_idx.get(e.seed, ()):
                pool.update(idx, won)

        wins = [int(e.terminal_reward > 0) for e in eps if e.terminal]
        wr_train = float(np.mean(wins)) if wins else float("nan")
        n_trunc = sum(int(not e.terminal) for e in eps)
        # launch firing rate: fraction of owned-planet decisions that fire
        # (choice>0) + mean launches per learner turn. Makes a freeze (never fires)
        # or an over-fire visible in the log directly, not inferred from win-rate.
        # launch-SIZE buckets (absolute ships fired): exposes whether the policy
        # sprays scattered 1-5-ship launches (noise) or consolidates into larger
        # strikes, and how that mix shifts across training. HOLD rows (send==0)
        # are excluded; buckets are fractions of FIRED launches.
        SIZE_EDGES = (1, 6, 16, 31)        # bucket lowers: [1-5],[6-15],[16-30],[31+]
        SIZE_LABELS = ("1-5", "6-15", "16-30", "31+")
        size_counts = [0] * len(SIZE_EDGES)
        n_fire = n_dec = n_turns_tot = 0
        for e in eps:
            n_turns_tot += e.turns
            for d in e.decisions:
                fired = d.choice > 0
                n_fire += int(fired.sum())
                n_dec += int(d.choice.numel())
                if bool(fired.any()):
                    s = d.send_amt[fired]
                    for bi, lo in enumerate(SIZE_EDGES):
                        hi = SIZE_EDGES[bi + 1] if bi + 1 < len(SIZE_EDGES) else float("inf")
                        size_counts[bi] += int(((s >= lo) & (s < hi)).sum())
        launch_rate = n_fire / max(1, n_dec)            # P(fire | owned planet)
        launch_per_turn = n_fire / max(1, n_turns_tot)  # launches per learner turn
        size_total = max(1, sum(size_counts))
        size_frac = {f"size_{lab}": c / size_total
                     for lab, c in zip(SIZE_LABELS, size_counts)}

        t1 = time.time()
        m = ppo_update(model, bc0, critic, opt_pi, opt_v, eps, temperature=args.tau,
                       kl_beta=kl_beta, ent_coef=args.ent_coef, epochs=args.epochs,
                       minibatch=args.minibatch, value_epochs=args.value_epochs,
                       target_kl=args.target_kl, separated=separated,
                       gate_ent_coef=args.gate_ent_coef)
        update_s = time.time() - t1

        # EMA target-network anchor (#1): the KL anchor (bc0) Polyak-trails the current
        # policy. No selection — it always moves with the policy, can't pin to a fossil.
        if args.teacher_ema_tau > 0.0:
            with torch.no_grad():
                for pa, p in zip(bc0.parameters(), model.parameters()):
                    pa.lerp_(p.detach(), args.teacher_ema_tau)

        # throughput for cross-run comparison: total agent-environment transitions
        # this iter (games x turns x seats) over the iteration wall (collect+update).
        # This is the standard RL "environment steps/sec". Sum per-episode seats so it
        # stays correct under mixed-regime (2p and 4p games in the same iter).
        env_steps = sum(e.turns * e.players for e in eps)
        sps = env_steps / max(1e-9, collect_s + update_s)

        # Per-exploiter learner win-rate (pool.win EMA) + games faced THIS iter, so a
        # mastered extra opponent is visible directly: win climbs toward 1.0 and PFSP
        # stops sampling it (faced->0) -> no more signal there, time to stop / make a
        # new exploiter. 'evicted' = FIFO-dropped from the pool (raise --pool-size).
        # idx is stable within the iter (pool.add runs after this log block).
        extra_wr = {}
        if extra_tracked:
            idx_faced = {}
            for idxs in seed_to_idx.values():
                for ix in idxs:
                    if ix >= 0:
                        idx_faced[ix] = idx_faced.get(ix, 0) + 1
            parts = []
            for label, sd in extra_tracked:
                cur = next((i for i, s in enumerate(pool.snaps) if s is sd), None)
                if cur is None:
                    extra_wr[label] = None
                    parts.append(f"{label}=evicted")
                else:
                    extra_wr[label] = pool.win[cur]
                    parts.append(f"{label}={pool.win[cur]:.2f}(n{idx_faced.get(cur, 0)})")
            print(f"[pp-ppo] it={it:03d} exploit_wr {' '.join(parts)}", flush=True)

        row = {"iter": it, "kl_beta": kl_beta, "wr_train": wr_train,
               "turns_mean": float(np.mean([e.turns for e in eps])),
               "truncated": n_trunc, "launch_rate": launch_rate,
               "launch_per_turn": launch_per_turn, "shape_coef": shape_now,
               "time_collect_s": collect_s, "time_update_s": update_s,
               "env_steps": env_steps, "sps": sps, "extra_wr": extra_wr,
               **size_frac, **m}
        size_str = "/".join(f"{size_frac['size_' + lab]:.2f}" for lab in SIZE_LABELS)
        print(f"[pp-ppo] it={it:03d} wr_train={wr_train:.2f} fire={launch_rate:.2f}"
              f"({launch_per_turn:.1f}/turn) sz[{'/'.join(SIZE_LABELS)}]={size_str} "
              f"ent={m['entropy']:.3f} "
              f"gent={m['gate_entropy']:.3f} "
              f"klBC0={m['kl_bc0']:.4f} akl={m['approx_kl']:+.4f}"
              f"{'*' if m['early_stop'] else ''} clip={m['clip_frac']:.2f} "
              f"EV={m['ev']:.2f} beta={kl_beta:.2f} recs={m['records']} "
              f"trunc={n_trunc} t[c/u]={collect_s:.0f}/{update_s:.0f}s "
              f"sps={sps:.0f}", flush=True)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

        if (it + 1) % args.snapshot_every == 0:
            pool.add(model)
        if (it + 1) % args.eval_every == 0:
            # Selection metric = MAXIMIN over the STATIONARY refs: score = min(prod_high,
            # frozen BC) at eval_players. prod_high alone picked a passive prod_high-
            # SPECIALIST (better benchmark, worse competition elo); the BC leg forbids
            # that. snap_min is a printed MONITOR only (drift/specialization gauge) — NOT
            # a gate. The KL anchor is the EMA target above; selection is fully decoupled.
            score, parts, dph, stage = _selection_eval()
            seg = " ".join(f"{k}={v:.3f}" for k, v in parts.items())
            print(f"[pp-ppo] it={it:03d} EVAL [maximin={score:.3f}] {seg} "
                  f"(prod_high {dph})", flush=True)
            if stage:
                print(f"[pp-ppo] it={it:03d} {_fmt_stage(stage)}", flush=True)
            # Preserve EVERY evaluated checkpoint in its own it{NNN}/ folder (+ eval.json)
            # — nothing is lost; you pick the deployment checkpoint from these at the end.
            _atomic_save(_ckpt(it, parts["prod_high"]), os.path.join(f"it{it:03d}", "pp_ppo.pt"))
            with open(os.path.join(args.out, f"it{it:03d}", "eval.json"), "w") as fh:
                json.dump({"iter": it, "maximin": score, **parts}, fh, indent=2)
            # best.pt = NOISE-TOLERANT pointer to the running-max maximin: save it whenever
            # the static maximin is within --best-noise-tol of the all-time max, so a noisy
            # near-tie still advances best.pt to the latest checkpoint (no brittle argmax).
            # `best` only ratchets up. No teacher coupling, no snap gate.
            if score >= best - args.best_noise_tol:
                best = max(best, score)
                _atomic_save(_ckpt(it, parts["prod_high"]), "pp_ppo_best.pt")
                print(f"[pp-ppo] best.pt <- it={it:03d} maximin {score:.3f} "
                      f"(prod_high={parts['prod_high']:.3f}; running max {best:.3f})",
                      flush=True)


if __name__ == "__main__":
    main()
