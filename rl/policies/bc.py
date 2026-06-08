"""Inference decode for a trained BCPolicy (diagnostic, not the deployed agent).

Mirrors `policies.random_masked.act` -- the same autoregressive masking path
`source_mask -> target_mask(source) -> amount_mask(source, target)` followed by
the lazy `confirm` (aim_angle) -- but scores each head with the trained net and
replays the per-step state (committed fraction / n_launched / remaining spare)
the heads were trained on. After every confirmed launch the masker's `committed`
updates, so the next step's `_snapshot_step_state` reflects it (the Phase-3
inference loop the training change anticipated).

BC is a warm-start imitation target; this lets you watch what it does, not a
production agent.
"""
import numpy as np
import torch

from .. import config
from ..contract import LaunchToken
from ..train_bc import BCPolicy, _snapshot_step_state

MAX_REJECTS = 16          # bound aim_angle rejection retries per turn (as in random_masked)


def load(path, device="cpu"):
    """Load a train_bc checkpoint into an eval-mode BCPolicy. Returns (model, ckpt)."""
    ckpt = torch.load(path, map_location=device)
    model = BCPolicy(
        hidden=ckpt.get("hidden", 128),
        source_edges=ckpt.get("source_edges", False),
        planet_attn=ckpt.get("planet_attn", False),
        planet_attn_heads=ckpt.get("planet_attn_heads", 4),
        target_inbound=ckpt.get("target_inbound", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _batch1(tensors, device):
    """One-example batch dict matching train_bc._tensor_batch's keys."""
    def t(arr):
        return torch.tensor(np.stack([arr]), device=device)
    return {
        "planets": t(tensors.planets), "planet_mask": t(tensors.planet_mask),
        "fleets": t(tensors.fleets), "fleet_mask": t(tensors.fleet_mask),
        "glob": t(tensors.glob), "edges": t(tensors.edges),
    }


def _pick(logits, mask_list, rng, greedy):
    """Argmax (greedy) or masked-softmax sample over a head's logits."""
    mask = torch.tensor(np.asarray(mask_list, dtype=bool)[None, :], device=logits.device)
    masked = logits.masked_fill(~mask, -1e9)
    if not bool(mask.any()):
        return None
    if greedy:
        return int(masked.argmax(dim=-1).item())
    probs = torch.softmax(masked, dim=-1)[0].cpu().numpy()
    total = probs.sum()
    if not np.isfinite(probs).all() or total <= 0:
        return None
    return int(rng.choice(len(probs), p=probs / total))


def _pick_source(logits, mask_list, masker, rng, greedy, mode):
    """Source selection under a diagnostic `mode` (source-substitution A/B):

      - "head" : the trained source head, unchanged (`_pick`).
      - "det"  : ignore the head -- pick the legal source with the most available
                 ships (a trivial deterministic source-picker; "fire from the
                 planet that can actually execute"). Probes whether the head is
                 worse than a no-learning rule.
      - "top3" : the head's top-3 legal sources, re-ranked by available ships.
                 Probes whether the 53%->77% (top1->top3) gap is recoverable.

    Tie-break is by available ships then lowest row index (reproducible). Returns
    a row index, or None when no legal/available source exists (mirrors `_pick`)."""
    if mode == "head":
        return _pick(logits, mask_list, rng, greedy)
    mask = np.asarray(mask_list, dtype=bool)
    legal = [int(r) for r in np.nonzero(mask)[0]]
    avail = {}
    for r in legal:
        src = masker._src(r)
        if src is not None:
            avail[r] = masker.available(src)
    if not avail:
        return None
    if mode == "top3":
        masked = logits[0].masked_fill(
            ~torch.tensor(mask, device=logits.device), -1e9)
        k = min(3, len(legal))
        top = [int(i) for i in torch.topk(masked, k).indices.cpu().numpy()]
        cands = [i for i in top if i in avail] or list(avail)
    elif mode == "det":
        cands = list(avail)
    else:  # pragma: no cover - guard
        raise ValueError(f"unknown source_mode {mode!r}")
    return max(cands, key=lambda r: (avail[r], -r))


@torch.no_grad()
def act(player_obs, model, device="cpu", greedy=True, rng=None,
        stop_threshold=0.5, max_launches=config.K_MAX_LAUNCHES, stats=None,
        stop_bias=0.0, source_mode="head", stop_gate=None,
        stop_gate_threshold=None):
    """Decode a StructuredAction (list[LaunchToken]) for one seat.

    greedy=True takes argmax heads and stops when P(stop) >= stop_threshold;
    greedy=False samples each head and stops with probability P(stop).

    `source_mode` ("head"|"det"|"top3") selects how the source is chosen -- the
    source-substitution diagnostic (see `_pick_source`); "head" is the unmodified
    trained behavior.

    `stop_gate` optionally overrides only the stop probability with a diagnostic
    tree gate. With `stop_gate_threshold`, the gate is deterministic:
    launch iff P(launch) >= threshold. Neural source/target/amount heads remain
    unchanged."""
    if rng is None:
        rng = np.random.default_rng()
    gs = player_obs.gs
    masker = player_obs.masker()
    batch = _batch1(player_obs.tensors, device)
    planet_h, ctx = model.encode(batch)

    action = []
    rejects = 0
    stop_probs = []
    neural_stop_probs = []
    gate_launch_probs = []
    term = "cap"
    while len(action) < max_launches:
        if not masker.any_source():
            term = "no_source_hold" if not action else "no_source_after"
            break
        committed, inbound, scalars = _snapshot_step_state(gs, masker)
        committed_t = torch.tensor(committed[None, :], device=device)
        inbound_t = torch.tensor(inbound[None, :], device=device)
        scalars_t = torch.tensor(scalars[None, :], device=device)

        stop_logit = model.stop_logits(ctx, scalars_t) + float(stop_bias)
        neural_p_stop = float(torch.sigmoid(stop_logit).item())
        p_stop = neural_p_stop
        gate_stop = None
        if stop_gate is not None:
            if stop_gate_threshold is None:
                p_stop = float(stop_gate.predict_stop_prob(player_obs, scalars))
            else:
                launch_p = float(stop_gate.predict_launch_prob(player_obs, scalars))
                p_stop = 1.0 - launch_p
                gate_stop = launch_p < float(stop_gate_threshold)
                gate_launch_probs.append(launch_p)
        neural_stop_probs.append(neural_p_stop)
        stop_probs.append(p_stop)
        if gate_stop is not None:
            if gate_stop:
                term = "stop"
                break
        elif greedy:
            if p_stop >= stop_threshold:
                term = "stop"
                break
        elif rng.random() < p_stop:
            term = "stop"
            break

        src_idx = _pick_source(
            model.source_logits(planet_h, ctx, committed_t,
                                batch["edges"], batch["planet_mask"]),
            masker.source_mask(), masker, rng, greedy, source_mode)
        if src_idx is None:
            term = "dead_end_source"
            break
        src_t = torch.tensor([src_idx], device=device)
        tgt_idx = _pick(
            model.target_logits(planet_h, ctx, batch["edges"], src_t, inbound_t),
            masker.target_mask(src_idx), rng, greedy)
        if tgt_idx is None:
            term = "dead_end_target"
            break
        tgt_t = torch.tensor([tgt_idx], device=device)
        amt_idx = _pick(
            model.amount_logits(planet_h, ctx, batch["edges"], src_t, tgt_t),
            masker.amount_mask(src_idx, tgt_idx), rng, greedy)
        if amt_idx is None:
            term = "dead_end_amount"
            break

        if masker.confirm(src_idx, tgt_idx, amt_idx) > 0:
            action.append(LaunchToken(src_idx, tgt_idx, amt_idx))
        else:
            rejects += 1
            if rejects >= MAX_REJECTS:
                term = "reject_cap"
                break
    if stats is not None:
        stats["stop_probs"] = stop_probs
        if stop_gate is not None:
            stats["neural_stop_probs"] = neural_stop_probs
        if gate_launch_probs:
            stats["gate_launch_probs"] = gate_launch_probs
        stats["term"] = term
        stats["rejects"] = rejects
        stats["confirmed"] = list(masker.launches)
    return action
