"""Opponent pool for PPO self-play (Phase-3 component 5).

A "punishing opponent in the loop" is the prerequisite for policy *shape* to mean
anything: vs a trivially-winnable frozen self, the learner over-launches without
penalty (gate-#4 finding). The pool mixes:
  - **mirror**  : the current learner (shared weights),
  - **anchor**  : frozen snapshots of past learners,
  - **scripted**: the `main_agent` heuristic (strong, punishes waste).

`new_agent` is deliberately NOT here -- it is the reserved, untouched eval
benchmark; training against it would contaminate the headline metric.

Scripted leak-safety: `main_agent.agent()` keeps a *module-global* `_pending`
that is never reset between games, so reusing it would leak fleet-tracking state
across episodes. `scripted_opponent` instead mirrors `agent()`'s body with its
own per-instance `PendingFleets` (fresh per game). `tests/test_opponent_equivalence`
pins this adapter to the real `agent()` so any `main_agent` drift fails loudly.
"""
import copy
import random


def scripted_opponent(name="main_agent"):
    """A raw kaggle agent fn `obs -> moves`, leak-safe (own per-game pending).

    Mirrors `main_agent.agent`'s body exactly (see test_opponent_equivalence) but
    binds a fresh `PendingFleets` in the closure instead of the module global, so
    each opponent instance (one per game) starts with clean fleet tracking.
    """
    if name != "main_agent":
        raise ValueError(f"unknown scripted opponent {name!r} "
                         "(new_agent is eval-only; not a training opponent)")
    from main_agent.execution import intents_to_moves
    from main_agent.pending import PendingFleets
    from main_agent.planning.stages import plan_assignments
    from main_agent.state import GameState
    from main_agent.tactical import TacticalView

    pending = PendingFleets()        # per-instance -> per-game; no module-global leak

    def fn(obs):
        gs = GameState(obs)
        view = TacticalView.from_gamestate(gs)
        pending.refresh(gs, view)
        intents = plan_assignments(gs, view, pending, None)
        return intents_to_moves(intents, gs, pending, None)

    return fn


def frozen_anchor(model):
    """A frozen, eval-mode, no-grad deep copy of `model` for use as an opponent."""
    anchor = copy.deepcopy(model)
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor.eval()
    return anchor


class OpponentPool:
    """Samples an opponent per game: mirror / anchor / scripted.

    `sample(current_model, rng)` returns `(kind, handle)`:
      - ("neural", model)   -> play that model on the opponent seat (seat_models),
      - ("scripted", fn)    -> a FRESH raw agent fn (own pending) via env.opponents.
    Kinds with no available handle (e.g. no anchors yet) are dropped and their
    weight redistributed.
    """

    def __init__(self, weights=None, scripted_names=("main_agent",), anchors=None):
        self.weights = dict(weights or {"mirror": 0.5, "anchor": 0.3, "scripted": 0.2})
        self.scripted_names = tuple(scripted_names)
        self.anchors = list(anchors or [])

    def add_anchor(self, model):
        """Snapshot the current learner as a frozen anchor."""
        self.anchors.append(frozen_anchor(model))

    def _available(self):
        kinds, ws = [], []
        for kind, w in self.weights.items():
            if w <= 0:
                continue
            if kind == "anchor" and not self.anchors:
                continue
            if kind == "scripted" and not self.scripted_names:
                continue
            kinds.append(kind)
            ws.append(w)
        return kinds, ws

    def sample(self, current_model, rng):
        kinds, ws = self._available()
        kind = rng.choices(kinds, weights=ws, k=1)[0]
        if kind == "mirror":
            return "neural", current_model
        if kind == "anchor":
            return "neural", rng.choice(self.anchors)
        return "scripted", scripted_opponent(rng.choice(self.scripted_names))
