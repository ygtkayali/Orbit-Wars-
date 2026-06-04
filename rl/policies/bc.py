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
    model = BCPolicy(hidden=ckpt.get("hidden", 128)).to(device)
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


@torch.no_grad()
def act(player_obs, model, device="cpu", greedy=True, rng=None,
        stop_threshold=0.5, max_launches=config.K_MAX_LAUNCHES):
    """Decode a StructuredAction (list[LaunchToken]) for one seat.

    greedy=True takes argmax heads and stops when P(stop) >= stop_threshold;
    greedy=False samples each head and stops with probability P(stop)."""
    if rng is None:
        rng = np.random.default_rng()
    gs = player_obs.gs
    masker = player_obs.masker()
    batch = _batch1(player_obs.tensors, device)
    planet_h, ctx = model.encode(batch)

    action = []
    rejects = 0
    while len(action) < max_launches:
        if not masker.any_source():
            break
        committed, scalars = _snapshot_step_state(gs, masker)
        committed_t = torch.tensor(committed[None, :], device=device)
        scalars_t = torch.tensor(scalars[None, :], device=device)

        p_stop = float(torch.sigmoid(model.stop_logits(ctx, scalars_t)).item())
        if greedy:
            if p_stop >= stop_threshold:
                break
        elif rng.random() < p_stop:
            break

        src_idx = _pick(model.source_logits(planet_h, ctx, committed_t),
                        masker.source_mask(), rng, greedy)
        if src_idx is None:
            break
        src_t = torch.tensor([src_idx], device=device)
        tgt_idx = _pick(
            model.target_logits(planet_h, ctx, batch["edges"], src_t),
            masker.target_mask(src_idx), rng, greedy)
        if tgt_idx is None:
            break
        tgt_t = torch.tensor([tgt_idx], device=device)
        amt_idx = _pick(
            model.amount_logits(planet_h, ctx, batch["edges"], src_t, tgt_t),
            masker.amount_mask(src_idx, tgt_idx), rng, greedy)
        if amt_idx is None:
            break

        if masker.confirm(src_idx, tgt_idx, amt_idx) > 0:
            action.append(LaunchToken(src_idx, tgt_idx, amt_idx))
        else:
            rejects += 1
            if rejects >= MAX_REJECTS:
                break
    return action
