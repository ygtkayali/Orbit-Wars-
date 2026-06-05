"""Opponent pool for PPO self-play (Phase-3 component 5).

The league's job is to supply *terminal-outcome contrast*: the shaped reward is a
critic reparameterization (`V_shaped=V_env-Phi`) that injects zero new signal into
the policy gradient (see `tests/test_shaped_invariance`), so the only anti-flood /
skill signal comes from winning some games and losing others. A contrast-free pool
(symmetric mirror coin-flips + co-moving anchors + a single uniformly-lost strong
scripted game) leaves the normalized advantages as outcome-noise. The fix is a
graded, *beatable* curriculum. The pool mixes:
  - **mirror**     : the current learner (shared weights),
  - **anchor**     : frozen snapshots of past learners,
  - **static_<t>** : a frozen `Static League/heuristic_<t>.py` heuristic (graded by
                     historical rank; 400 ~ barely attacks, easiest to beat). These
                     provide the beatable contrast band (win-rate ~0.3-0.7) the
                     mirror/anchor seats cannot. Difficulty ramps via
                     `StaticCurriculum` (win-rate-gated tier promotion).

`new_agent` -- and, for now, the strongest heuristics (1000=current main.py, 1100)
-- are deliberately NOT here: `new_agent` is the reserved untouched eval benchmark,
and the 1000/1100 tiers are held out until the learner can clear the lower tiers.

Leak-safety (the load-bearing correctness invariant). These raw agents keep
*module-global* mutable state (`main_agent._pending`; `heuristic_800._target_ledger`;
heavy globals in 1100) and Python modules are singletons, so naive reuse leaks
fleet/ledger state across episodes -- worse under the `--workers` spawn pool.
`scripted_opponent` rebinds `main_agent`'s body to a fresh per-instance
`PendingFleets`; `static_opponent` re-execs the heuristic module into a fresh
namespace per game so its globals start clean. `tests/test_opponent_equivalence`
pins the `main_agent` adapter and `tests/test_static_opponent` pins static isolation.
"""
import copy
import importlib.util
import itertools
import os
import pathlib
import random

import numpy as np

# Static League heuristics live alongside the repo root (sibling of the `rl/` pkg).
# `ORBITWARS_STATIC_DIR` overrides the location -- used by the Kaggle port, which
# stages the dir under a space-free name (the space in "Static League" is awkward in
# a Kaggle dataset). Default is unchanged so local runs/tests are unaffected.
_STATIC_DIR = pathlib.Path(
    os.environ.get("ORBITWARS_STATIC_DIR")
    or (pathlib.Path(__file__).resolve().parent.parent / "Static League"))
_static_load_counter = itertools.count()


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


def static_opponent(tier, strength=1.0):
    """A raw kaggle agent fn for `Static League/heuristic_<tier>.py`, leak-safe,
    with a continuous `strength in (0, 1]` *launch-budget handicap*.

    Leak-safety: the heuristic modules keep module-global mutable state (e.g.
    `heuristic_800`'s `_target_ledger`), and Python caches modules as singletons --
    so importing once and reusing the agent across games would leak that state
    between episodes (and across the spawn-pool workers). We instead re-exec the
    module into a *fresh, private namespace* per call (one call == one game), so its
    globals start clean. The re-exec is cheap: only the heuristic's own body runs;
    its `import`s resolve from `sys.modules`. The fresh module is never inserted into
    `sys.modules`, so it is garbage-collected after the game and cannot collide.

    Handicap: `strength` scales the ships committed by every launch
    (`[from, angle, ships] -> [from, angle, round(ships*strength)]`, launches that
    round below 1 are dropped). Under-sending makes captures fail, so strength is a
    smooth, monotonic-ish weakness knob -- the continuous rung between discrete tiers
    (the kaggle interpreter owns seed-driven start ships/production, so this
    output-side budget is the only handicap we can apply without desyncing it).
    `strength >= 1` is the unmodified agent.
    """
    path = _STATIC_DIR / f"heuristic_{tier}.py"
    if not path.exists():
        raise FileNotFoundError(f"static heuristic not found: {path}")
    name = f"_static_h{tier}_{next(_static_load_counter)}"   # unique => no collision
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                              # fresh globals per call
    agent = mod.agent

    def _safe_agent(obs):
        # The static heuristics can raise at planet-less endgame states -- e.g.
        # heuristic_400:236 / heuristic_600 do `min(... for p in gs.my_planets)`
        # with no planets, and a seat that lost every planet but still has fleets in
        # transit is NOT yet eliminated, so the engine still polls it. Such a seat
        # has no legal launch anyway, so treat any failure as "no moves" rather than
        # letting it kill the whole training run. The frozen Static League files are
        # left untouched; this guards them from the rollout side.
        try:
            return agent(obs) or []
        except Exception:
            return []

    if strength >= 1.0:
        return _safe_agent                                   # tiers 400-800: agent(obs)

    def fn(obs):
        out = []
        for m in _safe_agent(obs):                           # [from_planet_id, angle, ships]
            ships = int(round(m[2] * strength))
            if ships >= 1:
                out.append([m[0], m[1], ships])
        return out

    return fn


def frozen_anchor(model):
    """A frozen, eval-mode, no-grad deep copy of `model` for use as an opponent."""
    anchor = copy.deepcopy(model)
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor.eval()
    return anchor


class OpponentPool:
    """Samples an opponent per game from a flat label->weight distribution.

    Labels and what they resolve to (`sample` returns `(mechanism, handle, bucket)`):
      - "mirror"            -> ("neural",   learner,                  "mirror")
      - "anchor"            -> ("neural",   a frozen snapshot,        "anchor")
      - "static_<t>"        -> ("scripted", static_opponent(<t>),     "static")
      - "static_<t>@<s>"    -> ("scripted", static_opponent(<t>,<s>), "static")
      - "scripted"          -> ("scripted", scripted_opponent(...),   "scripted")  # legacy
    `mechanism` selects the rollout path (neural seat_models vs env.opponents raw
    fn); `bucket` is the diagnostics/curriculum key. All static games -- whatever the
    current tier/handicap -- bucket under the single stable key "static", so the
    `StaticCurriculum` controller reads one win-rate regardless of difficulty. The
    optional `@<s>` suffix is a launch-budget handicap (strength in (0,1]); without
    it the agent runs at full strength. Labels with no available handle (anchor
    before any snapshot) are dropped and re-weighted.

    The static label is owned by `StaticCurriculum` in the training loop; the pool
    just samples whatever flat `weights` it currently holds, which keeps the parallel
    workers oblivious to the controller (they receive the resolved label+weight).
    """

    def __init__(self, weights=None, anchors=None):
        self.weights = dict(weights or {"mirror": 0.3, "anchor": 0.2, "static_400": 0.5})
        self.anchors = list(anchors or [])

    def add_anchor(self, model):
        """Snapshot the current learner as a frozen anchor."""
        self.anchors.append(frozen_anchor(model))

    def _available(self):
        labels, ws = [], []
        for label, w in self.weights.items():
            if w <= 0:
                continue
            if label == "anchor" and not self.anchors:
                continue
            labels.append(label)
            ws.append(w)
        return labels, ws

    def sample(self, current_model, rng):
        labels, ws = self._available()
        label = rng.choices(labels, weights=ws, k=1)[0]
        if label == "mirror":
            return "neural", current_model, "mirror"
        if label == "anchor":
            return "neural", rng.choice(self.anchors), "anchor"
        if label == "scripted":
            return "scripted", scripted_opponent("main_agent"), "scripted"
        if label.startswith("static_"):
            spec = label.split("_", 1)[1]                     # "<tier>" or "<tier>@<s>"
            tier_s, _, strength_s = spec.partition("@")
            tier = int(tier_s)
            strength = float(strength_s) if strength_s else 1.0
            return "scripted", static_opponent(tier, strength), "static"
        raise ValueError(f"unknown opponent label {label!r}")


class StaticCurriculum:
    """Self-balancing continuous-difficulty controller over the static heuristics.

    Instead of discrete tier unlocks (whose 400->600 spacing was too coarse to keep
    the learner in the contrast band), difficulty is a single float `d in
    [0, len(tiers)]`:

        tier_idx = clamp(floor(d), last)      # which heuristic file
        handicap = d - tier_idx in [0, 1]     # how strong, within that tier
        strength = strength_floor + (1 - strength_floor) * handicap

    So within a tier the launch-budget handicap (see `static_opponent`) sweeps
    continuously from weak (`strength_floor`) to full strength, and full-strength
    tier N (handicap 1) sits right next to weak tier N+1 (handicap 0) -- overlapping
    rungs, infinitely fine. There is a SINGLE static slot at the current `d`.

    The controller is a proportional win-rate regulator (PLR-flavoured): each iter it
    nudges `d` toward keeping the static win-rate near `target` (~0.5). It pushes
    harder only when the windowed win-rate is comfortably above `up` (~0.6) and backs
    off when it craters below `down` (~0.3); in the `[down, up)` deadband it holds.
    Demotion is symmetric, so the learner is never stranded above the band on a tier
    it can't beat. A rolling `window` of (win_sum, n) and a `min_games` floor keep it
    from chasing per-iter noise.

    Lives in the parent process only; `weights()` (which encodes the resolved
    tier+handicap in the label) is broadcast to the workers each iter, and
    `update(...)` consumes the merged "static" win-rate.
    """

    def __init__(self, tiers=(400, 600, 800), w_mirror=0.3, w_anchor=0.2,
                 w_static=0.5, target=0.5, up=0.6, down=0.3, gain=0.25,
                 window=4, min_games=20, strength_floor=0.25, d_init=0.0):
        self.tiers = tuple(tiers)
        self.w_mirror, self.w_anchor, self.w_static = w_mirror, w_anchor, w_static
        self.target, self.up, self.down, self.gain = target, up, down, gain
        self.min_games = min_games
        self.strength_floor = strength_floor
        self.d_max = float(len(self.tiers))                  # last tier @ full strength
        self.difficulty = float(min(max(d_init, 0.0), self.d_max))
        from collections import deque
        self._hist = deque(maxlen=window)                    # (win_sum, n) per iter

    def _resolve(self, d):
        """(tier, strength) for difficulty `d`."""
        idx = min(int(d), len(self.tiers) - 1)               # floor, clamped to last
        handicap = min(d - idx, 1.0)                         # [0,1]
        strength = self.strength_floor + (1.0 - self.strength_floor) * handicap
        return self.tiers[idx], strength

    @property
    def tier(self):
        return self._resolve(self.difficulty)[0]

    @property
    def strength(self):
        return self._resolve(self.difficulty)[1]

    def weights(self):
        """Resolve the current flat OpponentPool weight dict (one static slot)."""
        w = {}
        if self.w_mirror > 0:
            w["mirror"] = self.w_mirror
        if self.w_anchor > 0:
            w["anchor"] = self.w_anchor
        tier, strength = self._resolve(self.difficulty)
        label = f"static_{tier}" if strength >= 1.0 else f"static_{tier}@{strength:.3f}"
        w[label] = self.w_static
        return w

    def update(self, win_rate, terminated):
        """Feed a finished iteration's per-bucket `win_rate` + `terminated` counts.

        Appends the "static" bucket's (win_sum, n) to the rolling window and, once
        the windowed sample is large enough, nudges `difficulty` toward `target`
        (up when win-rate >= `up`, down when <= `down`, hold in between). Returns a
        telemetry dict on a move (old/new difficulty, win-rate, tier, strength),
        else None.
        """
        n = terminated.get("static", 0)
        if n:
            wr = win_rate.get("static", float("nan"))
            if not np.isnan(wr):
                self._hist.append((wr * n, n))
        tot_w = sum(ws for ws, _ in self._hist)
        tot_n = sum(nn for _, nn in self._hist)
        if tot_n < self.min_games:
            return None
        wr = tot_w / tot_n
        if not (wr >= self.up or wr <= self.down):           # deadband -> hold
            return None
        old = self.difficulty
        self.difficulty = min(max(old + self.gain * (wr - self.target), 0.0), self.d_max)
        if self.difficulty == old:
            return None
        self._hist.clear()                                   # fresh window after a move
        tier, strength = self._resolve(self.difficulty)
        return {"old_d": old, "new_d": self.difficulty, "win_rate": wr,
                "tier": tier, "strength": strength}
