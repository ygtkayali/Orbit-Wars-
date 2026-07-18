"""Competition submission runtime for the arena per-planet BC.

Runs a trained folded-head BC checkpoint as a live Kaggle ``agent(obs)``.

The closed-loop harness (``arena_bc_harness``) featurizes from a lockstep
``BatchedEngine`` seeded by the episode seed and stepped with BOTH players'
moves. A live submission has neither the seed nor the opponent's moves — but it
does not need them: the observation already carries the full board (planets,
fleets, comets, angular velocity, initial planets), and ``BatchedView`` recomputes
planet rotation from ``init_pos`` + ``angvel`` (movement_view.build, lines ~97).

So instead of a seeded+stepped engine, this builds the feature inputs DIRECTLY
from each observation: ``_ObsState`` is a lightweight engine-substitute that
supplies exactly the tensor attributes ``BatchedView`` + ``bc_features`` read off
``eng`` (no ``BatchedEngine``, no kaggle env, no seed). The only otherwise
seed-derived input is the future comet schedule; current comets are held at their
present position over the horizon (a bounded approximation — comets are rare and
second-order, and the features are exact on comet-free turns).

Decode mirrors ``arena_bc_harness.decode`` (sample the folded {HOLD|target}
categorical, then the amount). Entry points: ``make_agent(weights_path)`` returns
a callable agent; ``agent(obs)`` is a module-level singleton (weights from the
``BC_WEIGHTS`` env var or ``bc_weights.pt`` beside this file).
"""
from __future__ import annotations

import math
import os
import sys

import torch

# repo layout: rl.* lives under archive/ (self-contained, built to bundle).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prod_rl.arena.movement_view import BatchedView   # noqa: E402
from prod_bc.arena_features import bc_features         # noqa: E402
from prod_bc.arena_bc_model import ArenaPerPlanetBC    # noqa: E402
from rl.geometry import aim_angle                      # noqa: E402
from rl.state import GameState                         # noqa: E402

AMOUNT_FRACS = (0.25, 0.5, 0.75, 1.0)   # mirror prod_bc.arena_extract.AMOUNT_FRACS
_REACH = 2                              # edge channel index for `reachable`
# Softmax temperature on the per-planet {HOLD|target} categorical. <1 sharpens
# toward the mode, cutting the long tail of low-probability launches (the
# "scatter" of many tiny independent launches per turn) without the hard freeze
# pure argmax causes. 0.7 concentrates fire toward the expert's rate (~6 -> ~1.8
# launches/turn) and lifts win-rate vs new_agent 50% -> 77% (no retrain).
DECODE_TEMP = 0.7
# FOLDED head only: additive bias on the HOLD logit before the {HOLD|target}
# softmax. MUST stay 0.0 — >0 freezes the folded head (documented). <0 over-fires.
DECODE_HOLD_BIAS = 0.0
# SEPARATED head only: bias on the independent fire/HOLD gate
# (fire_logit = -(hold + DECODE_GATE_BIAS)); >0 = fire LESS. +0.5 is the swept
# closed-loop peak for the 256/5-day model (vs prod_high: +0.5->0.350, +1.0->0.300);
# the separated gate over-fires on OOD states. Re-sweep per model. This is the deploy
# "whether to fire" knob, orthogonal to DECODE_TEMP.
DECODE_GATE_BIAS = 0.5
# Pick the most-likely amount-fraction bucket instead of sampling it — biases
# toward whole "big shots" over partial dribbles. False = original sampled decode.
DECODE_AMOUNT_ARGMAX = False
# Capture off-by-one floor. The engine flips a planet only if attacker N > garrison
# G; N == G annihilates the garrison but leaves the planet at the ORIGINAL owner
# with 0 ships (no capture, fleet wasted). The coarse amount buckets (fraction of
# SOURCE ships) land on exactly N == G often early game (few ships), so a chosen
# "capture" silently fails. When True, the decode bumps send by exactly 1 ONLY in
# that off-by-one case (attack target, send == G, source can spare the +1) so the
# launch actually captures with a 1-ship garrison. NOT a +1 on every capture (that
# would be a systematic source drain); fires only on the broken boundary -> rare,
# one-directional, source-bounded. Default OFF for a clean A/B.
CAPTURE_PLUS_ONE = False
# Neutral capture guard. A neutral planet never produces or reinforces, so any send
# <= its garrison can NEVER capture (engine flips on N > G) — it only annihilates/dents
# and wastes the fleet (the 18-vs-18 two-wave failure). When True, an intended NEUTRAL
# capture is sized up to garrison+1 if the source can afford it, else SKIPPED so the
# source accumulates and captures cleanly next turn. Neutral-only: denting an ENEMY
# garrison still has value, so enemies are left to the model (+ CAPTURE_PLUS_ONE). This
# is the decode-time equivalent of the arena_features `capturable` (>) fix, for models
# trained before that fix (no re-featurize needed). Set False for a clean A/B.
NEUTRAL_CAPTURE_GUARD = True


def _getter(obs):
    """obs may be a dict or a kaggle Struct — return a uniform key getter."""
    if hasattr(obs, "get"):
        return obs.get
    return lambda k, d=None: getattr(obs, k, d)


def _num_players(get):
    """Infer the player count (engine A) from the owners present, floored at 2.
    proj_strength buckets per-owner and only needs A > max owner id; absent
    higher owners contribute 0."""
    owners = [int(p[1]) for p in (get("planets") or []) if int(p[1]) >= 0]
    owners += [int(f[1]) for f in (get("fleets") or []) if int(f[1]) >= 0]
    seat = int(get("player", 0) or 0)
    return max(owners + [seat, 1]) + 1


class _ObsState:
    """Minimal engine-substitute (B=1): holds exactly the tensors BatchedView and
    bc_features read off `eng`, built from one observation. No seed, no stepping."""

    def __init__(self, obs, players, horizon, device="cpu"):
        get = _getter(obs)
        d = torch.device(device)
        f64 = torch.float64
        self.B = 1
        self.A = int(players)
        self.device = d

        planets = list(get("planets") or [])               # [id,owner,x,y,r,ships,prod]
        comet_ids = set(get("comet_planet_ids", []) or [])
        init = {int(p[0]): p for p in (get("initial_planets") or [])}
        P = max(len(planets), 1)

        self.pid = torch.full((1, P), -1, dtype=torch.long, device=d)
        self.owner = torch.full((1, P), -1, dtype=torch.long, device=d)
        self.pos = torch.zeros(1, P, 2, dtype=f64, device=d)
        self.init_pos = torch.zeros(1, P, 2, dtype=f64, device=d)
        self.radius = torch.zeros(1, P, dtype=f64, device=d)
        self.ships = torch.zeros(1, P, dtype=f64, device=d)
        self.prod = torch.zeros(1, P, dtype=f64, device=d)
        self.alive = torch.zeros(1, P, dtype=torch.bool, device=d)
        self.is_comet = torch.zeros(1, P, dtype=torch.bool, device=d)
        for i, p in enumerate(planets):
            pid_ = int(p[0])
            self.pid[0, i] = pid_
            self.owner[0, i] = int(p[1])
            self.pos[0, i, 0] = float(p[2]); self.pos[0, i, 1] = float(p[3])
            self.radius[0, i] = float(p[4])
            self.ships[0, i] = float(p[5]); self.prod[0, i] = float(p[6])
            self.alive[0, i] = True
            self.is_comet[0, i] = pid_ in comet_ids
            q = init.get(pid_)                              # initial_planets has no comets
            self.init_pos[0, i, 0] = float(q[2]) if q else float(p[2])
            self.init_pos[0, i, 1] = float(q[3]) if q else float(p[3])

        self.angvel = torch.tensor([float(get("angular_velocity", 0.0) or 0.0)],
                                   dtype=f64, device=d)
        self.step_count = torch.tensor([int(get("step", 0) or 0)], dtype=torch.long, device=d)

        # comet schedule: obs `comets` carries each comet's FULL future path plus
        # the current path_index, so we reproduce the engine schedule EXACTLY (no
        # seed, no extrapolation — comet tracks are curved). The view computes
        # cur_idx = step-1-spawn_call and wants it == path_index at offset 0, so
        # spawn_call = step-1-path_index; paths[k]/path_len mirror the obs path.
        comet_paths = {}                              # pid -> (path[list[[x,y]]], path_index)
        for grp in (get("comets") or []):
            cg = grp.get if hasattr(grp, "get") else (lambda k, d=None: getattr(grp, k, d))
            pidx = int(cg("path_index", 0) or 0)
            for cid, pth in zip(cg("planet_ids") or [], cg("paths") or []):
                comet_paths[int(cid)] = (pth, pidx)
        Lmax = max([len(p) for p, _ in comet_paths.values()] + [1])
        self.spawn_call = torch.full((1, P), -10**9, dtype=torch.long, device=d)
        self.path_len = torch.zeros(1, P, dtype=torch.long, device=d)
        self.paths = torch.full((1, P, Lmax, 2), -99.0, dtype=f64, device=d)
        step0 = int(self.step_count[0])
        for i in range(len(planets)):
            cid = int(self.pid[0, i])
            if cid in comet_paths:
                pth, pidx = comet_paths[cid]
                self.path_len[0, i] = len(pth)
                self.spawn_call[0, i] = step0 - 1 - pidx
                for k, xy in enumerate(pth):
                    self.paths[0, i, k, 0] = float(xy[0]); self.paths[0, i, k, 1] = float(xy[1])

        # fleets: kaggle Fleet = (id, owner, x, y, angle, from_planet_id, ships)
        fleets = list(get("fleets") or [])
        Fc = max(len(fleets), 1)
        self.f_alive = torch.zeros(1, Fc, dtype=torch.bool, device=d)
        self.f_owner = torch.full((1, Fc), -1, dtype=torch.long, device=d)
        self.f_id = torch.full((1, Fc), -1, dtype=torch.long, device=d)
        self.f_ships = torch.zeros(1, Fc, dtype=f64, device=d)
        self.f_pos = torch.zeros(1, Fc, 2, dtype=f64, device=d)
        self.f_dir = torch.zeros(1, Fc, 2, dtype=f64, device=d)   # (cos, sin)
        for i, fl in enumerate(fleets):
            self.f_alive[0, i] = True
            self.f_id[0, i] = int(fl[0]); self.f_owner[0, i] = int(fl[1])
            self.f_pos[0, i, 0] = float(fl[2]); self.f_pos[0, i, 1] = float(fl[3])
            ang = float(fl[4])
            self.f_dir[0, i, 0] = math.cos(ang); self.f_dir[0, i, 1] = math.sin(ang)
            self.f_ships[0, i] = float(fl[6])


def decode(model, f, gs, view, generator, separated=False):
    """Faithful decode (mirrors arena_bc_harness.decode): per owned planet, SAMPLE
    the move, then the amount. -> [[from_id, angle, ships], ...].

    folded:    one {HOLD|target} categorical (HOLD == row 0).
    separated: an independent fire/HOLD gate P(fire)=sigmoid(-(hold+DECODE_HOLD_BIAS))
               then target ~ softmax(tl/DECODE_TEMP). NOTE the separated gate wants a
               POSITIVE DECODE_HOLD_BIAS (~+1.0 per the closed-loop sweep: it over-fires
               on OOD states); the FOLDED gate must keep DECODE_HOLD_BIAS=0.0 (>0 freezes)."""
    planets, pmask, edges = f["planets"], f["planet_mask"], f["edges"]
    emb, ctx = model.encode(planets, pmask, f["fleets"], f["fleet_mask"], f["glob"], edges)
    own = (planets[0, :, 0] > 0.5) & pmask[0]
    pid_row = view.planet_ids[0]
    reach_all = edges[0, :, :, _REACH] > 0.5
    b0 = torch.zeros(1, dtype=torch.long, device=planets.device)
    moves = []
    for src in own.nonzero(as_tuple=True)[0].tolist():
        sr = torch.tensor([src], device=planets.device)
        hold = model.hold_logits_batched(emb, ctx, b0, sr)[0]
        tl = model.target_logits_batched(emb, ctx, edges, b0, sr)[0]
        reach = reach_all[src].clone(); reach[src] = False; reach &= pmask[0]
        tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
        if separated:
            if not bool(reach.any()):
                continue                                            # no reachable target -> HOLD
            fire_logit = -(hold.view(1) + DECODE_GATE_BIAS)
            if not bool(torch.bernoulli(torch.sigmoid(fire_logit), generator=generator)):
                continue                                            # gate -> HOLD
            tgt = int(torch.multinomial(torch.softmax(tl / DECODE_TEMP, 0), 1,
                                        generator=generator))
        else:
            combined = torch.cat([hold.view(1) + DECODE_HOLD_BIAS, tl])  # [1+P], row 0 == HOLD
            choice = int(torch.multinomial(torch.softmax(combined / DECODE_TEMP, 0), 1,
                                           generator=generator))
            if choice == 0:
                continue
            tgt = choice - 1
        al = model.amount_logits_batched(emb, ctx, edges, b0, sr,
                                         torch.tensor([tgt], device=planets.device))[0]
        bucket = (int(al.argmax()) if DECODE_AMOUNT_ARGMAX
                  else int(torch.multinomial(torch.softmax(al, 0), 1, generator=generator)))
        src_id, tgt_id = int(pid_row[src]), int(pid_row[tgt])
        sp = gs.planet_by_id.get(src_id)
        if sp is None or tgt_id not in gs.planet_by_id:
            continue
        send = min(int(sp.ships), max(1, int(round(AMOUNT_FRACS[bucket] * int(sp.ships)))))
        if send <= 0:
            continue
        # Neutral capture guard: never throw a fleet at a neutral it can't take. A send
        # <= garrison only annihilates/dents (engine flips on N > G); size up to a clean
        # capture if affordable, else hold and let the source accumulate.
        if NEUTRAL_CAPTURE_GUARD and gs.planet_by_id[tgt_id].owner == -1:
            g = int(gs.planet_by_id[tgt_id].ships)
            if send <= g:
                if int(sp.ships) > g:
                    send = g + 1                                    # one-wave capture
                else:
                    continue                                        # can't capture -> hold
        # Capture off-by-one floor (default off): a send EXACTLY equal to the
        # target's garrison annihilates it without flipping (engine: capture needs
        # N > G). Bump by 1 so an intended capture actually lands — only for an
        # attack (not own-planet staging) and only if the source can spare it.
        if CAPTURE_PLUS_ONE and not bool(own[tgt]):
            tgt_garrison = int(gs.planet_by_id[tgt_id].ships)
            if send == tgt_garrison and send + 1 <= int(sp.ships):
                send += 1
        angle = aim_angle(sp.x, sp.y, sp.radius, tgt_id, gs.planet_by_id,
                          gs.orbiting_planet_ids, gs.angular_velocity, send,
                          gs.comet_groups, gs.comet_planet_ids, turn=gs.turn)
        if angle is None:
            continue
        moves.append([src_id, float(angle), int(send)])
    return moves


class BCAgent:
    """Loads a checkpoint and plays it as a live agent off raw observations."""

    def __init__(self, weights_path, device="cpu", seed=0):
        ck = torch.load(weights_path, map_location=device, weights_only=False)
        # Arch config is TOP-LEVEL for a BC checkpoint, but nested under
        # "model_kwargs" for a PPO checkpoint (train_pp_ppo). The weights ("model")
        # are the same ArenaPerPlanetBC either way — PPO just fine-tunes the BC — so
        # accept both layouts and the same submission/decode serves both.
        cfg = ck.get("model_kwargs") or ck
        self.model = ArenaPerPlanetBC(
            cfg.get("hidden", 128), arch=cfg.get("arch", "deepset"),
            n_layers=cfg.get("n_layers", 2), n_heads=cfg.get("n_heads", 4),
            hm=cfg.get("hm", 64)).to(device)
        self.model.load_state_dict(ck["model"]); self.model.eval()
        self.separated = bool(ck.get("separated", False))   # separated head -> separated decode
        self.horizon = int(ck.get("horizon") or cfg.get("horizon") or 18)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device); self.gen.manual_seed(int(seed))

    def features(self, obs):
        """Build (state, view, feature-dict, GameState) from one observation."""
        get = _getter(obs)
        players = _num_players(get)
        seat = int(get("player", 0) or 0)
        state = _ObsState(obs, players, self.horizon, self.device)
        view = BatchedView(state, self.horizon).build()
        pid = torch.tensor([seat], device=self.device)
        gof = torch.zeros(1, dtype=torch.long, device=self.device)
        f = bc_features(view, state, pid, gof, self.horizon)
        return state, view, f, GameState(obs)

    @torch.no_grad()
    def act(self, obs):
        _state, view, f, gs = self.features(obs)
        return decode(self.model, f, gs, view, self.gen, separated=self.separated)

    __call__ = act


def make_agent(weights_path, device="cpu", seed=0):
    """Return a callable `agent(obs) -> moves` bound to a checkpoint."""
    return BCAgent(weights_path, device=device, seed=seed)


_AGENT = None


def agent(obs):
    """Module-level singleton agent. Weights from $BC_WEIGHTS or bc_weights.pt
    beside this file."""
    global _AGENT
    if _AGENT is None:
        path = os.environ.get("BC_WEIGHTS") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "bc_weights.pt")
        _AGENT = make_agent(path)
    return _AGENT.act(obs)
