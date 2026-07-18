"""NeuralPolicy: the RL rollout decoder (Phase-3 component 2).

Decodes a turn's StructuredAction with the trained `ActorCritic`, mirroring
`policies.bc.act`'s masked autoregressive loop **byte-for-byte** in its emitted
tokens (so the BC warm-start transfers), while additionally threading the data
PPO needs: per-step log-probs, entropies, and a state value.

The action's log-prob is the sum of every sub-token log-prob **including the
per-step STOP Bernoulli**, each taken over the **masked** distribution (after
`masked_fill`), per roadmap section-1:
    log pi(a_t|s_t) = sum_i[ log pi(STOP_i) + (if continue) log pi(src_i)
                             + log pi(tgt_i|src_i) + log pi(amt_i) ]

A single primitive -- `score_steps` -- computes that sum (and per-head entropy)
from the recorded `StepRecord`s. It is used **both** at collection (to fill the
old-policy log-prob) and at the PPO update (new-policy log-prob), so the PPO
ratio cannot drift between the two. Recompute is teacher-forced on the stored
masks / step-states (the same pattern BC training uses), so no masker/aim replay
is needed at update time.
"""
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from . import config
from .contract import LaunchToken
from .train_bc import _as_bool_array, _snapshot_step_state

MAX_REJECTS = 16          # bound aim_angle rejection retries per turn (as in policies.bc)
_HEADS = ("stop", "src", "tgt", "amt")


@dataclass
class StepRecord:
    """One decision in the turn's autoregressive sequence (teacher-forcing unit).

    `stop_label` is 1 for the terminating STOP, 0 for a continue-then-launch step.
    For a launch step the chosen indices and the exact masks/step-state used are
    stored so `score_steps` recomputes log-probs against the identical masked
    distribution at PPO update time.
    """
    stop_label: int
    step_scalars: np.ndarray                 # feeds the stop head
    step_committed: np.ndarray | None = None  # feeds the source head
    step_inbound: np.ndarray | None = None    # feeds the target head (opt-in)
    source_mask: np.ndarray | None = None
    target_mask: np.ndarray | None = None
    amount_mask: np.ndarray | None = None
    src: int | None = None
    tgt: int | None = None
    amt: int | None = None


@dataclass
class TrajStep:
    """One env turn's policy output + everything PPO needs to score it later."""
    tensors: object                          # ObsTensors (rebuild the batch on recompute)
    steps: list                              # list[StepRecord]
    tokens: list                             # list[LaunchToken] -- == policies.bc.act output
    logp: float                              # old-policy summed log-prob (from score_steps)
    entropy: float                           # total entropy (sum over heads/steps)
    entropies: dict = field(default_factory=dict)   # per-head entropy (STOP saturation watch)
    value: float = 0.0                       # critic V(s) for this turn


def _batch1(tensors, device):
    """One-example batch dict (with edges) matching train_bc._tensor_batch keys."""
    def t(arr):
        return torch.tensor(np.stack([arr]), device=device)
    return {
        "planets": t(tensors.planets), "planet_mask": t(tensors.planet_mask),
        "fleets": t(tensors.fleets), "fleet_mask": t(tensors.fleet_mask),
        "glob": t(tensors.glob), "edges": t(tensors.edges),
    }


def _bernoulli_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def _masked_log_probs(logits_row, mask_bool):
    """log-softmax + entropy over the masked distribution for one head.

    `logits_row` is [n]; `mask_bool` a bool tensor [n]. Invalid entries are
    `masked_fill`ed before the softmax (the gate-3 correctness requirement), so
    their probability is ~0 and they do not contribute to entropy."""
    masked = logits_row.masked_fill(~mask_bool, -1e9)
    logp = F.log_softmax(masked, dim=-1)
    ent = -(logp.exp() * logp).sum()
    return logp, ent


def _draw(logits_row, mask_list, rng, greedy):
    """Pick an index over the masked distribution -- identical to policies.bc._pick.

    greedy -> argmax of the masked logits; sampling -> rng.choice over the masked
    softmax (same draw as bc._pick so token sequences match bit-for-bit). Returns
    None when no entry is legal (mirrors bc._pick)."""
    mask = torch.tensor(np.asarray(mask_list, dtype=bool), device=logits_row.device)
    masked = logits_row.masked_fill(~mask, -1e9)
    if not bool(mask.any()):
        return None
    if greedy:
        return int(masked.argmax(dim=-1).item())
    probs = torch.softmax(masked, dim=-1).cpu().numpy()
    total = probs.sum()
    if not np.isfinite(probs).all() or total <= 0:
        return None
    return int(rng.choice(len(probs), p=probs / total))


def score_steps(model, tensors, steps, device="cpu"):
    """Teacher-forced log-prob + per-head entropy for a turn's StepRecords.

    The SINGLE scoring primitive: called at collection (old log-prob, under
    no_grad via `act`) and at the PPO update (new log-prob, under grad). Returns
    (logp_sum, total_entropy, per_head_entropy_dict). Holds (no launches) score 0.
    """
    if not steps:
        zero = torch.zeros((), device=device)
        return zero, zero, {h: 0.0 for h in _HEADS}

    batch = _batch1(tensors, device)
    planet_h, ctx = model.encode(batch)
    edge_h = None
    source_edge_summary = None

    def ensure_edge_cache():
        nonlocal edge_h, source_edge_summary
        if edge_h is None:
            edge_h = model.edge(batch["edges"])
        if source_edge_summary is None and getattr(model, "source_edges", False):
            source_edge_summary = model._source_edge_summary(
                batch["edges"], batch["planet_mask"], edge_h=edge_h)
        return edge_h, source_edge_summary

    logp = torch.zeros((), device=device)
    ent = {h: torch.zeros((), device=device) for h in _HEADS}

    for rec in steps:
        scalars_t = torch.tensor(rec.step_scalars[None, :], device=device)
        p_stop = torch.sigmoid(model.stop_logits(ctx, scalars_t)).clamp(1e-6, 1 - 1e-6)
        logp = logp + (p_stop.log() if rec.stop_label == 1 else (1 - p_stop).log()).squeeze()
        ent["stop"] = ent["stop"] + _bernoulli_entropy(p_stop).squeeze()
        if rec.stop_label == 1:
            continue

        committed_t = torch.tensor(rec.step_committed[None, :], device=device)
        inbound_t = torch.tensor(rec.step_inbound[None, :], device=device)
        src_t = torch.tensor([rec.src], device=device)
        tgt_t = torch.tensor([rec.tgt], device=device)
        edge_h_cur, source_edge_summary_cur = ensure_edge_cache()
        src_logits = model.source_logits(
            planet_h, ctx, committed_t, batch["edges"], batch["planet_mask"],
            edge_h=edge_h_cur, source_edge_summary=source_edge_summary_cur)[0]
        tgt_logits = model.target_logits(
            planet_h, ctx, batch["edges"], src_t, inbound_t, edge_h=edge_h_cur)[0]
        amt_logits = model.amount_logits(
            planet_h, ctx, batch["edges"], src_t, tgt_t, edge_h=edge_h_cur)[0]

        for head, logits, mask, idx in (
            ("src", src_logits, rec.source_mask, rec.src),
            ("tgt", tgt_logits, rec.target_mask, rec.tgt),
            ("amt", amt_logits, rec.amount_mask, rec.amt),
        ):
            mask_t = torch.tensor(mask, device=device)
            lp, e = _masked_log_probs(logits, mask_t)
            logp = logp + lp[idx]
            ent[head] = ent[head] + e

    total_ent = sum(ent.values())
    return logp, total_ent, {h: float(ent[h].detach()) for h in _HEADS}


@torch.no_grad()
def act(player_obs, model, device="cpu", greedy=True, rng=None,
        stop_threshold=0.5, max_launches=config.K_MAX_LAUNCHES, collect=True,
        stats=None, stop_bias=0.0):
    """Decode a turn's StructuredAction with the ActorCritic.

    Emitted `tokens` follow policies.bc.act's loop exactly (same any_source / stop
    / pick / confirm / reject logic and rng draw order). With `collect=True` also
    returns a `TrajStep` (recorded decisions + old log-prob/entropy from
    `score_steps` + critic value); with `collect=False` returns just the tokens
    (eval / opponent use).

    `stop_bias` is a STOP-head exploration shift applied ONLY to the sampling
    decision (negative => continue/launch more often). The recorded log-prob and
    entropy stay under the TRUE (unbiased) policy, so the PPO ratio is unaffected
    -- it is off-policy launch-exploration, annealed to 0 by the trainer. It exists
    to break the frozen-stop covariate-shift dead-zone (P(stop)->1 on the policy's
    own OOD states); the clipped surrogate keeps it safe.

    `stats` (opt-in dict) records, per turn, the termination reason and the
    confirm-rejection count -- to quantify the log-prob "small bias" (the only
    decisions whose log-prob is approximate are the dead-end continues and the
    rejected draws). Termination reasons: `stop` (sampled STOP, exact),
    `cap` (hit max_launches), `no_source_hold` (no legal source, 0 launches),
    `no_source_after` (no legal source after >=1 launch), `dead_end`
    (continue then empty src/tgt/amt mask), `reject_cap` (MAX_REJECTS hit).
    Only `dead_end` / `reject_cap` / nonzero rejects make a turn's log-prob
    approximate; the rest are exact.
    """
    if rng is None:
        rng = np.random.default_rng()
    gs = player_obs.gs
    masker = player_obs.masker()
    tensors = player_obs.tensors
    batch = _batch1(tensors, device)
    planet_h, ctx = model.encode(batch)
    edge_h = None
    source_edge_summary = None

    def ensure_edge_cache():
        nonlocal edge_h, source_edge_summary
        if edge_h is None:
            edge_h = model.edge(batch["edges"])
        if source_edge_summary is None and getattr(model, "source_edges", False):
            source_edge_summary = model._source_edge_summary(
                batch["edges"], batch["planet_mask"], edge_h=edge_h)
        return edge_h, source_edge_summary

    tokens, steps, rejects = [], [], 0
    logp_acc = torch.zeros((), device=device)
    ent_acc = {h: torch.zeros((), device=device) for h in _HEADS}
    term = None                                  # set on every break path; None => cap
    while len(tokens) < max_launches:
        if not masker.any_source():
            term = "no_source_hold" if not tokens else "no_source_after"
            break
        committed, inbound, scalars = _snapshot_step_state(gs, masker)
        scalars_t = torch.tensor(scalars[None, :], device=device)
        stop_logit = model.stop_logits(ctx, scalars_t)
        p_stop_t = torch.sigmoid(stop_logit).clamp(1e-6, 1 - 1e-6)   # TRUE prob -> logp
        p_stop = float(p_stop_t.item())
        # Exploration bias hits ONLY the sampling decision; p_stop_t (the recorded
        # log-prob/entropy) stays unbiased so the PPO ratio is consistent.
        p_stop_sample = (float(torch.sigmoid(stop_logit + stop_bias).item())
                         if stop_bias != 0.0 else p_stop)
        stop = ((p_stop_sample >= stop_threshold) if greedy
                else (rng.random() < p_stop_sample))
        if stop:
            steps.append(StepRecord(stop_label=1, step_scalars=scalars))
            logp_acc = logp_acc + p_stop_t.log().squeeze()
            ent_acc["stop"] = ent_acc["stop"] + _bernoulli_entropy(p_stop_t).squeeze()
            term = "stop"
            break

        committed_t = torch.tensor(committed[None, :], device=device)
        inbound_t = torch.tensor(inbound[None, :], device=device)
        src_mask = masker.source_mask()
        edge_h_cur, source_edge_summary_cur = ensure_edge_cache()
        src_logits = model.source_logits(
            planet_h, ctx, committed_t, batch["edges"], batch["planet_mask"],
            edge_h=edge_h_cur, source_edge_summary=source_edge_summary_cur)[0]
        src_idx = _draw(src_logits, src_mask, rng, greedy)
        if src_idx is None:
            term = "dead_end"
            break
        src_t = torch.tensor([src_idx], device=device)
        tgt_mask = masker.target_mask(src_idx)
        tgt_logits = model.target_logits(planet_h, ctx, batch["edges"], src_t,
                                         inbound_t, edge_h=edge_h)[0]
        tgt_idx = _draw(tgt_logits, tgt_mask, rng, greedy)
        if tgt_idx is None:
            term = "dead_end"
            break
        tgt_t = torch.tensor([tgt_idx], device=device)
        amt_mask = masker.amount_mask(src_idx, tgt_idx)
        amt_logits = model.amount_logits(
            planet_h, ctx, batch["edges"], src_t, tgt_t, edge_h=edge_h_cur)[0]
        amt_idx = _draw(amt_logits, amt_mask, rng, greedy)
        if amt_idx is None:
            term = "dead_end"
            break

        if masker.confirm(src_idx, tgt_idx, amt_idx) > 0:
            # Match score_steps(): rejected attempts are not recorded, so their
            # sampled logits must not contribute to the stored old-policy score.
            logp_acc = logp_acc + (1 - p_stop_t).log().squeeze()
            ent_acc["stop"] = ent_acc["stop"] + _bernoulli_entropy(p_stop_t).squeeze()
            for head, logits, mask, idx in (
                ("src", src_logits, src_mask, src_idx),
                ("tgt", tgt_logits, tgt_mask, tgt_idx),
                ("amt", amt_logits, amt_mask, amt_idx),
            ):
                mask_t = torch.tensor(mask, device=device)
                lp, e = _masked_log_probs(logits, mask_t)
                logp_acc = logp_acc + lp[idx]
                ent_acc[head] = ent_acc[head] + e
            tokens.append(LaunchToken(src_idx, tgt_idx, amt_idx))
            steps.append(StepRecord(
                stop_label=0, step_scalars=scalars, step_committed=committed,
                step_inbound=inbound,
                source_mask=_as_bool_array(src_mask, config.P_MAX),
                target_mask=_as_bool_array(tgt_mask, config.P_MAX),
                amount_mask=_as_bool_array(amt_mask, config.N_AMOUNT_BUCKETS),
                src=src_idx, tgt=tgt_idx, amt=amt_idx))
        else:
            rejects += 1
            if rejects >= MAX_REJECTS:
                term = "reject_cap"
                break

    if stats is not None:
        if term is None:
            term = "cap"
        stats["turns"] = stats.get("turns", 0) + 1
        stats[term] = stats.get(term, 0) + 1
        stats["rejects"] = stats.get("rejects", 0) + rejects
        if rejects:
            stats["turns_with_reject"] = stats.get("turns_with_reject", 0) + 1

    if not collect:
        return tokens
    ent = sum(ent_acc.values())
    per_head = {h: float(ent_acc[h].detach()) for h in _HEADS}
    value = float(model.value(batch).item())
    return tokens, TrajStep(tensors, steps, tokens, float(logp_acc), float(ent),
                            per_head, value)
