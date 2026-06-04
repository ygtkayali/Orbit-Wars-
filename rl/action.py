"""Structured action <-> [Intent] <-> engine moves.

Two compile paths, kept equivalent (see tests/test_compile_equivalence):

* `action_to_moves` -- the fidelity path: build `Intent`s (rl.types) and compile
  with the deterministic `intents_to_moves` (rl.execution, ported from main_agent).
  Used for tests and as the contract reference.

* `compile_action` -- the rollout hot path: reuse a TurnMasker's cached
  `aim_angle` (computed once in `confirm`) so each launch solves its angle a
  single time instead of twice (policy mask check + env compile). Equivalent to
  intents_to_moves for our solo intents (group_id=None, min_capture=0).

Geometry (`aim_angle`) and pending accounting are ported into rl/ — the package
is fully self-contained (no main_agent import).
"""
from .geometry import intercept_travel_turns
from .execution import intents_to_moves
from .types import Intent

from . import config, contract
from .masks import TurnMasker, resolve_amount


def _resolve_sends(gs, obs, action):
    """Resolve each token's send in order, tracking this-turn commitments.
    Mask-only (no aim_angle). Yields (src, tgt, send) for nonzero sends."""
    committed = {}
    for tok in action:
        src_id, tgt_id = obs.planet_ids[tok.source_row], obs.planet_ids[tok.target_row]
        if src_id < 0 or tgt_id < 0:
            continue
        src, tgt = gs.planet_by_id.get(src_id), gs.planet_by_id.get(tgt_id)
        if src is None or tgt is None:
            continue
        avail = int(src.ships) - committed.get(src_id, 0)
        send = resolve_amount(gs, src, tgt, tok.amount_bucket, avail)
        if send <= 0:
            continue
        committed[src_id] = committed.get(src_id, 0) + send
        yield src, tgt, send


def action_to_intents(gs, obs, action):
    """Resolve a StructuredAction into a list[Intent]."""
    intents = []
    for src, tgt, send in _resolve_sends(gs, obs, action):
        eta = gs.turn + intercept_travel_turns(
            send, src.x, src.y, tgt.id,
            gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
        )
        intents.append(Intent(
            from_planet_id=src.id, target_planet_id=tgt.id, num_ships=send,
            priority=contract.priority_for(tgt.owner, gs.player),
            group_id=None, min_capture=0, eta=eta,
        ))
    return intents


def action_to_moves(gs, obs, action, pending, trace=None):
    """Fidelity compile: StructuredAction -> moves via intents_to_moves."""
    return intents_to_moves(action_to_intents(gs, obs, action), gs, pending, trace)


def compile_action(gs, obs, action, pending, masker=None):
    """Rollout compile: reuse the masker's cached angles. If `masker` already
    has confirmed launches (policy path) they are used directly; otherwise the
    action is confirmed here once (NN path). Records pending for each move."""
    masker = masker if masker is not None else TurnMasker(gs, obs)
    if not masker.launches:
        for tok in action:
            masker.confirm(tok.source_row, tok.target_row, tok.amount_bucket)
    moves = []
    for src_id, tgt_id, send, angle, eta in masker.launches:
        moves.append([src_id, angle, send])
        pending.record(tgt_id, send, eta)
    return moves
