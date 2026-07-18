"""Batched per-planet episode collection for PPO (self-play + snapshot league).

The per-planet twin of `arena.rollout_batched`: drives B games (N = B x seats
lanes) to termination with the per-planet policy on every controlled seat, and
builds one `PPEpisode` per learner lane. Reward shaping is unchanged from the
validated residual recipe — Φ0 PBRS (`phi_lane`) + real terminal ±1, truncation
bootstrapped from the final critic features — so `episode_gae` / the critic warm
start carry straight over.

Two collectors, per the self-play-only mandate (NO scripted / static opponents):
 - `collect_pp_selfplay`: every lane is the sampled learner (mirror self-play).
 - `collect_pp_league`: learner on the controlled seat; the other seats are
   sampled from {mirror = current learner, snapshot = a frozen past policy}.
Only controlled (learner) lanes become episodes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from prod_rl.constants import (GAMMA, RESIGN_PHI, RESIGN_TURNS,
                               SHAPE_W_CAPTURE, SHAPE_W_PROD)
from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView
from prod_rl.arena.planner_batch import BatchedPlanner
from prod_rl.arena.rewards_batched import critic_features, phi_lane
from prod_rl.arena.rollout_batched import _lane_layout
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_bc.arena_features import bc_features
from prod_rl.pp_driver import BatchedPerPlanetDriver
from prod_rl.scripted_opp import inject_scripted

# Critic feature channels = the 8 base critic planet channels + the 2 FFA per-rival
# channels (owner_rel_strength=15, is_weakest_rival=16), and the full 14-d glob
# (base 10 + the 4 FFA globs: leader/weakest/rank/n_live). The FFA channels are
# constant in 2p (harmless) and carry the multi-opponent structure 4p value needs.
# _critic_planets() keeps the per-turn slice and the final/bootstrap row identical.
def _critic_planets(planets):
    return torch.cat([planets[..., :8], planets[..., 15:17]], dim=-1)


@dataclass
class PPDecision:
    """One owned-planet decision turn for a single lane (policy-loss unit)."""
    turn: int                    # local (live-turn) index -> advantage[turn]
    planets: torch.Tensor        # [P,DP]
    planet_mask: torch.Tensor    # [P]
    fleets: torch.Tensor         # [F,DF]
    fleet_mask: torch.Tensor     # [F]
    glob: torch.Tensor           # [DG]
    edges: torch.Tensor          # [P,P,DE]
    o_src: torch.Tensor          # [k] owned source slots
    choice: torch.Tensor         # [k] 0==HOLD else target_slot+1
    amount: torch.Tensor         # [k] bucket or -1
    send_amt: torch.Tensor       # [k] absolute ships fired (0 for HOLD) -- diag only
    reach: torch.Tensor          # [k,P] valid-target mask
    old_logp: float              # summed choice+amount log-prob of the turn


@dataclass
class PPEpisode:
    decisions: list              # list[PPDecision] (only turns with owned planets)
    critic_rows: list            # per live turn {planets[P,8],planet_mask[P],glob[10]}
    rewards: np.ndarray          # [T] shaped per live turn
    terminal: bool
    terminal_reward: float
    bootstrap_row: dict | None   # critic row at the final state (truncated only)
    turns: int
    opponent: str
    controlled: int
    seed: int
    players: int


def _critic_slice(f):
    """ShapedCritic rows from a batched bc_features dict: 8 base planet channels +
    2 FFA per-rival channels, and the full 14-d glob (see _critic_planets)."""
    return {"planets": _critic_planets(f["planets"]).detach().cpu().numpy().astype("float32"),
            "planet_mask": f["planet_mask"].detach().cpu().numpy(),
            "glob": f["glob"][..., :14].detach().cpu().numpy().astype("float32")}


def _shape_signal(view, pid, game_of):
    """Per-lane [N,2] = (owned-planet count, owned-production sum) at this state,
    ON DEVICE (transferred to host in one shot after the rollout loop). Used for
    the non-PBRS capture/production shaping (positive deltas only)."""
    own_m = (view.owner[game_of] == pid.view(-1, 1)) & view.alive0[game_of]   # [N,P]
    owned_pl = own_m.sum(1).to(torch.float32)
    owned_prod = (view.prod[game_of] * own_m).sum(1).to(torch.float32)
    return torch.stack([owned_pl, owned_prod], dim=-1)                        # [N,2] device


def _build_episodes(eng, driver, pid, game_of, seeds, players, max_turns,
                    record_mask, opp_labels, shape_coef=0.0, scripted=None):
    """Shared rollout loop + per-lane PPEpisode assembly (learner lanes only).

    `shape_coef>0` adds a dense NON-PBRS reward on positive per-turn deltas of
    owned planets / production (see constants.SHAPE_W_*); 0 (default) is the
    pure Φ0-PBRS + ±1 recipe.
    """
    A = players
    N = pid.shape[0]
    B = N // A
    H = driver.planner.cfg["horizon"]
    # Per-turn records stay ON-DEVICE through the loop — the only per-turn
    # device->host sync is the `while` condition. Everything else is moved to host
    # in one shot AFTER the loop, so on GPU the rollout pipeline runs without the
    # ~8 blocking syncs/turn the host-side recording used to force.
    dev = eng.device
    cf_dev = []                                           # per-turn critic slices (device, var P)
    phi_dev = []; live_dev = []; done_dev = []; shape_dev = []
    resign_streak = torch.zeros(B, dtype=torch.long, device=dev)   # consecutive decided turns/game
    turn = 0
    while not bool(eng.done.all()) and (max_turns is None or turn < max_turns):
        view = BatchedView(eng, horizon=H).build()
        phi_t = phi_lane(view, eng, pid, game_of)             # Phi0(s_t) per lane [N] (device)
        phi_dev.append(phi_t)
        if shape_coef > 0.0:
            shape_dev.append(_shape_signal(view, pid, game_of))
        live_dev.append((~eng.done)[game_of])
        launches = driver.take_turn(view, eng, pid, game_of)
        if scripted:                                          # route A: rule-based opponent lanes
            launches = inject_scripted(launches, eng, scripted, driver.planner,
                                       pid, game_of, players)
        f = driver.last_f                                     # critic slice of state s_t (pre-step)
        cf_dev.append({"planets": _critic_planets(f["planets"]).detach(),
                       "planet_mask": f["planet_mask"].detach(),
                       "glob": f["glob"][..., :14].detach()})
        eng.step(launches)
        # RESIGN (fully on-device): a game whose leader's Phi0 has stayed above
        # RESIGN_PHI for RESIGN_TURNS consecutive turns is adjudicated NOW to that
        # leader with a REAL ±1 (not a critic bootstrap) and frozen, so the batch
        # stops simulating already-won games (~60% of turns saved). Validated safe at
        # 0.8 (zero sign flips). Decisive terminal == the engine's own termination
        # signal, just earlier; the reward telescopes as term - phi(s_t).
        gdone = eng.done.clone()                              # [B] post-step, pre-resign
        phi_ba = phi_t.view(B, A)                             # [game, seat]
        decided = (phi_ba.amax(dim=1) > RESIGN_PHI) & ~gdone
        resign_streak = torch.where(decided, resign_streak + 1,
                                    torch.zeros_like(resign_streak))
        fire = (resign_streak >= RESIGN_TURNS) & ~gdone
        winners = phi_ba.argmax(dim=1)                        # [B] (used only where fire)
        rew = torch.full((B, A), -1.0, dtype=eng.rewards.dtype, device=dev)
        rew[torch.arange(B, device=dev), winners] = 1.0
        eng.rewards = torch.where(fire.view(B, 1), rew, eng.rewards)
        eng.done = eng.done | fire
        done_dev.append(eng.done[game_of])                   # turn t terminal: natural ∪ fired
        turn += 1
    n_turns = turn
    view = BatchedView(eng, horizon=H).build()
    fin = bc_features(view, eng, pid, game_of, H)   # full features -> same critic channels as cf_dev
    final_cf = {"planets": _critic_planets(fin["planets"]).cpu().numpy().astype("float32"),
                "planet_mask": fin["planet_mask"].cpu().numpy(),
                "glob": fin["glob"][..., :14].cpu().numpy().astype("float32")}
    phi_dev.append(phi_lane(view, eng, pid, game_of))         # index n_turns
    if shape_coef > 0.0:
        shape_dev.append(_shape_signal(view, pid, game_of))   # index n_turns

    # single host transfer of all per-turn records. Fixed-N tensors stack into one
    # [T,N] copy each; the variable-P critic slices transfer per turn but only here,
    # after the loop, so the rollout itself stayed sync-free.
    phi_np = torch.stack(phi_dev).cpu().numpy()               # [n_turns+1, N]
    live_np = (torch.stack(live_dev).cpu().numpy() if live_dev
               else np.zeros((0, N), dtype=bool))
    done_np = (torch.stack(done_dev).cpu().numpy() if done_dev
               else np.zeros((0, N), dtype=bool))
    shape_np = torch.stack(shape_dev).cpu().numpy() if shape_dev else None
    cf_np = [{"planets": c["planets"].cpu().numpy().astype("float32"),
              "planet_mask": c["planet_mask"].cpu().numpy(),
              "glob": c["glob"].cpu().numpy().astype("float32")} for c in cf_dev]

    # cap-adjudication: any game still undecided when the loop hit max_turns is
    # decided NOW by its current Φ0 leader (decisive ±1, NOT a critic bootstrap), so
    # a lower --max-turns just shortens games without re-introducing truncation.
    if not bool(eng.done.all()):
        phi_fin = phi_np[-1].reshape(B, A)                   # Φ0 at the final state
        not_done = ~eng.done.cpu().numpy()                   # [B]
        winners = phi_fin.argmax(1)
        nd_t = torch.as_tensor(not_done, device=eng.done.device)
        win_t = torch.as_tensor(winners, dtype=torch.long, device=eng.rewards.device)
        rew = torch.full((B, A), -1.0, dtype=eng.rewards.dtype, device=eng.rewards.device)
        rew[torch.arange(B, device=rew.device), win_t] = 1.0
        eng.rewards = torch.where(nd_t.view(B, 1), rew, eng.rewards)
        eng.done = eng.done | nd_t
        if done_np.shape[0]:                                 # last turn is terminal for these lanes
            done_np[-1][np.repeat(not_done, A)] = True

    term_np = eng.rewards[game_of, pid].cpu().numpy()        # [N] ±1 (decisive: resign/elim/cap)
    gdone_np = eng.done[game_of].cpu().numpy()
    rmask_np = record_mask.cpu().numpy()
    pid_np = pid.cpu().numpy()

    # pre-extract per-turn learner records to host (decisions only on learner lanes)
    episodes = []
    for n in range(N):
        if not rmask_np[n]:
            continue
        locals_t = np.nonzero([lv[n] for lv in live_np])[0]
        if locals_t.size == 0:
            continue
        rewards = np.zeros(locals_t.size, dtype=np.float32)
        crows = []; decisions = []
        for li, t in enumerate(locals_t):
            t = int(t)
            crows.append({"planets": cf_np[t]["planets"][n],
                          "planet_mask": cf_np[t]["planet_mask"][n],
                          "glob": cf_np[t]["glob"][n]})
            phi_t = float(phi_np[t][n])
            if done_np[t][n]:
                rewards[li] = float(term_np[n]) - phi_t
            else:
                rewards[li] = GAMMA * float(phi_np[t + 1][n]) - phi_t
                if shape_coef > 0.0:
                    # NON-PBRS: reward only POSITIVE deltas (captures / production
                    # gained) so it does not telescope away -> a real exploration
                    # push toward aggression. No terminal-turn shaping (no t+1).
                    d_pl = shape_np[t + 1][n, 0] - shape_np[t][n, 0]
                    d_prod = shape_np[t + 1][n, 1] - shape_np[t][n, 1]
                    rewards[li] += shape_coef * (
                        SHAPE_W_CAPTURE * max(0.0, float(d_pl))
                        + SHAPE_W_PROD * max(0.0, float(d_prod)))
            rec = driver.records[t]
            if rec is None:
                continue
            sel = (rec.o_b == n).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            old_lp = float((rec.choice_logp[sel] + rec.amount_logp[sel]).sum())
            f = rec.feats
            decisions.append(PPDecision(
                turn=li,
                planets=f["planets"][n], planet_mask=f["planet_mask"][n],
                fleets=f["fleets"][n], fleet_mask=f["fleet_mask"][n],
                glob=f["glob"][n], edges=f["edges"][n],
                o_src=rec.o_src[sel], choice=rec.choice[sel],
                amount=rec.amount[sel], send_amt=rec.send_amt[sel],
                reach=rec.reach[sel], old_logp=old_lp))
        terminal = bool(gdone_np[n])
        episodes.append(PPEpisode(
            decisions=decisions, critic_rows=crows, rewards=rewards, terminal=terminal,
            terminal_reward=float(term_np[n]) if terminal else 0.0,
            turns=int(locals_t.size), opponent=opp_labels[n], controlled=int(pid_np[n]),
            seed=int(seeds[n // A]),
            bootstrap_row=(None if terminal else {k: final_cf[k][n] for k in final_cf}),
            players=A))
    return episodes


def collect_pp_selfplay(model, seeds, *, players=2, temperature, greedy=False,
                        max_turns=None, generator=None, device="cpu", record=True,
                        separated=False, shape_coef=0.0):
    """Mirror self-play: every lane is the sampled learner. -> list[PPEpisode].

    `record=False` (critic warm start) skips per-turn on-device policy records —
    the episodes carry only critic_rows + shaped rewards (no decisions)."""
    B = len(seeds); A = players; N = B * A
    # Bound the engine's comet schedule / rotation table to the horizon we will
    # actually simulate: comets that spawn after `max_turns` are never observed,
    # so skipping them cuts construction and shrinks P (cheaper per-turn too).
    eng = BatchedEngine(seeds, players=A, device=device, max_steps=max_turns)
    planner = BatchedPlanner(N, players=A, device=eng.device)
    driver = BatchedPerPlanetDriver(model, planner, horizon=planner.cfg["horizon"],
                                    temperature=temperature, greedy=greedy,
                                    generator=generator, record=record, separated=separated)
    pid, game_of = _lane_layout(B, A, eng.device)
    record_mask = torch.ones(N, dtype=torch.bool, device=eng.device)
    return _build_episodes(eng, driver, pid, game_of, seeds, A, max_turns,
                           record_mask, ["self"] * N, shape_coef=shape_coef)


def collect_pp_league(model, seeds, specs_per_game, controlled_per_game, *,
                      players=2, temperature, max_turns=None, generator=None,
                      device="cpu", model_kwargs=None, separated=False, shape_coef=0.0):
    """League: learner (sampled) on the controlled seat of each game; the other
    seats are mirror (current learner) or snapshot (frozen policy), both sampled.
    Episodes built only for the controlled lanes.

    specs_per_game[b] is a list over the b-th game's NON-controlled seats, each
    ("self", None) or ("snapshot", state_dict)."""
    B = len(seeds); A = players; N = B * A
    # Bound the comet schedule / rotation table to the simulated horizon (see
    # collect_pp_selfplay): comets spawning after `max_turns` are never observed.
    eng = BatchedEngine(seeds, players=A, device=device, max_steps=max_turns)
    planner = BatchedPlanner(N, players=A, device=eng.device)
    pid, game_of = _lane_layout(B, A, eng.device)

    models = [model]                          # idx 0 = learner (and mirror)
    snap_models = {}                          # id(state_dict) -> models index (dedup)
    lane_idx = torch.zeros(N, dtype=torch.long, device=eng.device)
    scripted = {}                             # global lane n -> rule-based agent (route A)
    record_mask = torch.zeros(N, dtype=torch.bool, device=eng.device)
    opp_labels = ["self"] * N
    mk = model_kwargs or {}
    for b in range(B):
        cs = int(controlled_per_game[b])
        opp_seats = [p for p in range(A) if p != cs]
        specs = specs_per_game[b]
        first_opp = specs[0][0] if specs else "self"
        for p in range(A):
            n = b * A + p
            if p == cs:
                record_mask[n] = True
                opp_labels[n] = first_opp
                continue
            kind, payload = specs[opp_seats.index(p)]
            if kind == "self":
                lane_idx[n] = 0               # mirror = current learner
            elif kind == "snapshot":
                # one model instance per DISTINCT snapshot (the pool hands back the
                # same state_dict object for a given snapshot), shared across all its
                # lanes -> GPU model copies <= pool_size, and one _decode_model call
                # per distinct snapshot instead of one per lane.
                mi = snap_models.get(id(payload))
                if mi is None:
                    sm = ArenaPerPlanetBC(**mk).to(eng.device)
                    sm.load_state_dict(payload); sm.eval()
                    models.append(sm); mi = len(models) - 1
                    snap_models[id(payload)] = mi
                lane_idx[n] = mi
            elif kind == "scripted":
                # rule-based (Agents/) opponent: NN-decoded on lane idx 0 (wasted) then
                # its launches are OVERWRITTEN by the agent's moves in inject_scripted.
                scripted[n] = payload
            else:
                raise ValueError(f"pp league: unsupported opponent {kind}")
    driver = BatchedPerPlanetDriver(model, planner, horizon=planner.cfg["horizon"],
                                    temperature=temperature, generator=generator,
                                    lane_models=models, lane_model_idx=lane_idx,
                                    lane_greedy=torch.zeros(N, dtype=torch.bool, device=eng.device),
                                    separated=separated)
    return _build_episodes(eng, driver, pid, game_of, seeds, A, max_turns,
                           record_mask, opp_labels, shape_coef=shape_coef, scripted=scripted)
