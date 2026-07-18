"""Port-equivalence gate: the rl/ copies of the feature/physics layer must stay
byte-faithful to main_agent. This is the ONLY place main_agent is imported — a
dev/CI check, NOT part of the Kaggle submission. It asserts identical
TacticalView fields, aim_angle, intercept_travel_turns, and intents_to_moves
across random-launch-driven states on held-out seeds.

If this passes, rl/ is a faithful self-contained port and the cutover is safe.
"""
import math
import random

import numpy as np
from kaggle_environments import make

import main_agent.state as ms
import main_agent.tactical as mt
import main_agent.geometry as mg
import main_agent.execution as mex
from main_agent.planning.types import Intent as MIntent
from main_agent.pending import PendingFleets as MPend

import rl.state as rs
import rl.tactical as rt
import rl.geometry as rg
import rl.execution as rex
from rl.intent_types import Intent as RIntent
from rl.pending import PendingFleets as RPend
from rl import featurize as rf

EVAL_SEEDS = (900_000_001, 900_000_002, 900_000_003)
VIEW_FIELDS = (
    "inbound_friendly", "inbound_enemy", "inbound_enemy_pressure", "threat",
    "required_garrison", "future_gap", "future_required_garrison", "exposure",
    "security", "target_security", "exposure_danger_zone", "in_my_danger_zone",
    "combat_readiness",
)


def _random_moves(gs, rng):
    moves = []
    for p in gs.my_planets:
        if p.ships > 1 and rng.random() < 0.5:
            moves.append([p.id, rng.uniform(0.0, 2 * math.pi), max(1, int(p.ships) // 2)])
    return moves


def test_port_equivalence():
    for seed in EVAL_SEEDS:
        env = make("orbit_wars", configuration={"seed": seed})
        env.reset(num_agents=2)
        rng = random.Random(seed)
        for _ in range(20):
            raw0 = env.state[0]["observation"]
            raw1 = env.state[1]["observation"]
            mgs, rgs = ms.GameState(raw0), rs.GameState(raw0)
            mv = mt.TacticalView.from_gamestate(mgs)
            rv = rt.TacticalView.from_gamestate(rgs)
            for f in VIEW_FIELDS:
                assert getattr(mv, f) == getattr(rv, f), f"TacticalView.{f} diverged @seed={seed} t={mgs.turn}"

            tgts = (mgs.neutral_planets + mgs.enemy_planets)[:4]
            for s in mgs.my_planets[:3]:
                for tp in tgts:
                    send = max(1, int(s.ships) // 2)
                    am = mg.aim_angle(s.x, s.y, s.radius, tp.id, mgs.planet_by_id,
                                      mgs.orbiting_planet_ids, mgs.angular_velocity, send,
                                      mgs.comet_groups, mgs.comet_planet_ids, mgs.turn)
                    ar = rg.aim_angle(s.x, s.y, s.radius, tp.id, rgs.planet_by_id,
                                      rgs.orbiting_planet_ids, rgs.angular_velocity, send,
                                      rgs.comet_groups, rgs.comet_planet_ids, rgs.turn)
                    assert am == ar, f"aim_angle diverged src={s.id} tgt={tp.id}"
                    im = mg.intercept_travel_turns(send, s.x, s.y, tp.id, mgs.planet_by_id,
                                                   mgs.orbiting_planet_ids, mgs.angular_velocity)
                    ir = rg.intercept_travel_turns(send, s.x, s.y, tp.id, rgs.planet_by_id,
                                                   rgs.orbiting_planet_ids, rgs.angular_velocity)
                    assert im == ir, f"intercept diverged src={s.id} tgt={tp.id}"

            if mgs.my_planets and tgts:
                s, tp = mgs.my_planets[0], tgts[0]
                send = max(1, int(s.ships) // 2)
                eta = mg.intercept_travel_turns(send, s.x, s.y, tp.id, mgs.planet_by_id,
                                                mgs.orbiting_planet_ids, mgs.angular_velocity)
                mi = [MIntent(s.id, tp.id, send, "attack", None, 0, mgs.turn + eta)]
                ri = [RIntent(s.id, tp.id, send, "attack", None, 0, rgs.turn + eta)]
                assert mex.intents_to_moves(mi, mgs, MPend()) == rex.intents_to_moves(ri, rgs, RPend()), \
                    "intents_to_moves diverged"

            tens = rf.featurize(rgs, rv)
            assert np.isfinite(tens.planets).all() and np.isfinite(tens.glob).all()
            assert np.isfinite(tens.edges).all() and np.isfinite(tens.fleets).all()

            env.step([_random_moves(mgs, rng), _random_moves(rs.GameState(raw1), rng)])
