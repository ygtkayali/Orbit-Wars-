"""OrbitWarsEnv: a thin RL driver over the kaggle orbit_wars interpreter.

- Plays any subset of seats under external (policy) control; remaining seats are
  driven by injected raw kaggle agents (scripted opponents / policy snapshots).
- Builds per-seat (GameState, TacticalView, ObsTensors) and the Phi shaped
  reward each turn.
- Supports horizon truncation (curriculum) -- truncation is NOT a loss; the
  trainer bootstraps value at the cap.
- snapshot()/restore() via env.clone() with the hidden seed re-injected (the
  only hidden bit driving future comet spawns), verified deterministic.

The kaggle env is the change boundary; rl/ is self-contained (feature/physics
logic ported from main_agent, verified equivalent in tests/test_port_equivalence).
"""
import logging
from dataclasses import dataclass

# kaggle_environments eagerly imports every bundled env at package import, logging
# a block of OpenSpiel "Successfully loaded ..." INFO lines. The open_spiel module
# sets its own logger to INFO during that import, so bumping an ancestor level
# beforehand doesn't hold -- `logging.disable` (a global floor that overrides
# per-logger levels) does. Scope it to just the import, then restore so nothing
# else is muted. Covers every entrypoint + the spawn-pool workers (each re-imports).
_prev_disable = logging.root.manager.disable
logging.disable(logging.INFO)
try:
    from kaggle_environments import make
finally:
    logging.disable(_prev_disable)

from .state import GameState
from .tactical import TacticalView
from .pending import PendingFleets

from . import config
from .action import compile_action
from .featurize import featurize, ObsTensors
from .masks import TurnMasker
from .potential import Potential


@dataclass
class PlayerObs:
    player: int
    gs: GameState
    view: TacticalView
    tensors: ObsTensors
    _masker: TurnMasker = None

    def masker(self):
        """Cached single TurnMasker for this (player, turn) so the policy's
        `confirm` angle cache is reused by the env compile (no double aim)."""
        if self._masker is None:
            self._masker = TurnMasker(self.gs, self.tensors)
        return self._masker


class OrbitWarsEnv:
    def __init__(self, num_agents=2, controlled=None, opponents=None,
                 horizon=None, potential=None):
        self.num_agents = num_agents
        self.controlled = tuple(range(num_agents)) if controlled is None else tuple(controlled)
        self.opponents = dict(opponents or {})        # player -> raw agent fn
        self.horizon = horizon
        self.potential = potential or Potential()
        self.env = make("orbit_wars")
        self._pending = {}
        self._phi_prev = {}
        self._obs = {}
        self.seed = None

    # -- lifecycle -----------------------------------------------------------
    def reset(self, seed=None):
        self.seed = seed
        if seed is not None:
            self.env.configuration.seed = seed
        # Clear the hidden episode seed so a REUSED env honors the new seed: the
        # interpreter stashes seed on env.info and reuses it across resets, which
        # would otherwise replay the first game's seed/comets on every reset.
        self.env.info = None
        self.env.reset(num_agents=self.num_agents)
        self._pending = {p: PendingFleets() for p in self.controlled}
        self._obs = self._build_all_obs()
        self._phi_prev = {p: self.potential(self._obs[p].gs) for p in self.controlled}
        return {p: self._obs[p] for p in self.controlled}

    def _raw_obs(self, player):
        return self.env.state[player]["observation"]

    def _build_all_obs(self):
        obs = {}
        for p in self.controlled:
            gs = GameState(self._raw_obs(p))
            view = TacticalView.from_gamestate(gs)
            self._pending[p].refresh(gs, view)
            obs[p] = PlayerObs(p, gs, view, featurize(gs, view))
        return obs

    # -- step ----------------------------------------------------------------
    def step(self, actions):
        """actions: dict player->StructuredAction for controlled seats.

        Returns (obs, rewards, done, info):
          obs     - dict player->PlayerObs for controlled seats (next state)
          rewards - dict player->float shaped reward
          done    - bool (true terminal OR horizon truncation)
          info    - dict with 'truncated', 'turn', per-seat 'terminal_reward',
                    and 'illegal' (engine-rejected move count; must stay 0)
        """
        moves = [[] for _ in range(self.num_agents)]
        illegal = 0
        for p in self.controlled:
            act = actions.get(p) or []
            po = self._obs[p]
            compiled = compile_action(po.gs, po.tensors, act, self._pending[p],
                                      masker=po.masker())
            illegal += self._count_illegal(p, act, compiled)
            moves[p] = compiled
        for p, fn in self.opponents.items():
            moves[p] = fn(self._raw_obs(p)) or []

        self.env.step(moves)

        turn = self._raw_obs(self.controlled[0]).get("step", 0) if self.controlled else 0
        terminal = self.env.done
        truncated = self.horizon is not None and turn >= self.horizon and not terminal
        done = terminal or truncated

        self._obs = self._build_all_obs()

        rewards, terminal_rewards = {}, {}
        for p in self.controlled:
            term_r = 0.0
            if terminal:
                term_r = float(self.env.state[p].get("reward") or 0.0)
            # PBRS: the terminal/absorbing state has potential 0, so the last
            # transition's shaping is (-phi_prev) and the env reward stands alone
            # (avoids double-counting the terminal, preserving policy-invariance).
            phi_cur = 0.0 if terminal else self.potential(self._obs[p].gs)
            shaped = term_r + (config.GAMMA * phi_cur - self._phi_prev[p])
            rewards[p] = shaped
            terminal_rewards[p] = term_r
            self._phi_prev[p] = phi_cur

        info = {"truncated": truncated, "turn": turn,
                "terminal_reward": terminal_rewards, "illegal": illegal}
        return {p: self._obs[p] for p in self.controlled}, rewards, done, info

    def _count_illegal(self, player, action, compiled):
        """Sanity: how many launches the policy intended but the engine path
        dropped. With correct masks this MUST be 0 (Phase-1 gate 1)."""
        intended = sum(1 for _ in action)
        # compiled has at most one move per intended launch; fewer => a drop
        return max(0, intended - len(compiled))

    # -- snapshot / restore --------------------------------------------------
    def snapshot(self):
        clone = self.env.clone()
        return {"env": clone, "seed_info": dict(self.env.info or {}),
                "pending": {p: dict(self._pending[p].by_target) for p in self.controlled},
                "phi_prev": dict(self._phi_prev)}

    def restore(self, snap):
        self.env = snap["env"].clone()
        self.env.info = dict(snap["seed_info"])
        for p in self.controlled:
            self._pending[p] = PendingFleets(dict(snap["pending"][p]))
        self._phi_prev = dict(snap["phi_prev"])
        self._obs = self._build_all_obs()
        return {p: self._obs[p] for p in self.controlled}
