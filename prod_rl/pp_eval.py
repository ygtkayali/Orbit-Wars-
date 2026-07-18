"""Step-5: self-play-only evaluation for the per-planet PPO policy.

No static benchmarks. Two greedy, paired-seed match-ups answer the only two
questions that matter for a self-play run:
  - vs FROZEN BC0 (the warm-start clone): is PPO beating the policy it started
    from? (the real "did we learn anything" gate)
  - vs the current BEST snapshot: is the learner still ahead of its own past?

2P uses antithetic seat pairing (each seed played with the learner on each seat,
so map/seat advantage cancels). 4P seats the learner against copies of the
opponent and scores winner-take-all.
"""
from __future__ import annotations

import numpy as np
import torch

from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_rl.constants import RESIGN_PHI, RESIGN_TURNS
from prod_rl.arena.engine import BatchedEngine
from prod_rl.arena.movement_view import BatchedView
from prod_rl.arena.planner_batch import BatchedPlanner
from prod_rl.arena.rewards_batched import phi_lane
from prod_rl.arena.rollout_batched import _lane_layout
from prod_rl.pp_driver import BatchedPerPlanetDriver


def _adjudicate(eng, phi_ba, sel, B, A):
    """Force a decisive ±1 outcome for the games in `sel` (bool [B], on device) to
    their Φ0 leader, and mark them done. All tensors stay ON DEVICE (no host sync) —
    `phi_ba` is [B,A] on device, `sel` is a [B] bool on device."""
    winners = phi_ba.argmax(1)                                       # [B] device
    rew = torch.full((B, A), -1.0, dtype=eng.rewards.dtype, device=eng.rewards.device)
    rew[torch.arange(B, device=rew.device), winners] = 1.0
    eng.rewards = torch.where(sel.view(B, 1), rew, eng.rewards)
    eng.done = eng.done | sel


# Stage turns for the richer (non-binary) eval — opening/early markers. Captured
# vs prod_high only, as compact per-iter deltas (ship/planet/prod lead + mean ship
# advantage) so a flat win-rate still shows WHERE the game is being won or lost
# (e.g. ship@40 < 0 = the opening passivity, measured every eval instead of by hand).
STAGE_TURNS = (15, 40, 100)


def _seat_totals(eng, B, A):
    """Per-seat (ships, planets, prod) [B,A] on device — non-comet, alive planets."""
    owner = eng.owner
    alive = eng.alive & ~eng.is_comet
    ships, prod = eng.ships, eng.prod
    sh = torch.zeros(B, A, device=ships.device, dtype=ships.dtype)
    pl = torch.zeros(B, A, device=ships.device, dtype=ships.dtype)
    pr = torch.zeros(B, A, device=ships.device, dtype=ships.dtype)
    for a in range(A):
        m = (owner == a) & alive
        sh[:, a] = (ships * m).sum(1)
        pl[:, a] = m.sum(1).to(ships.dtype)
        pr[:, a] = (prod * m).sum(1)
    return sh, pl, pr


def _seat_adv(tot, controlled, A):
    """Controlled seat's total minus the MEAN of the other seats -> [B] advantage."""
    mine = tot[:, controlled]
    others = (tot.sum(1) - mine) / max(1, A - 1)
    return mine - others


def _play(learner, opp_model, seeds, controlled, *, players, horizon, device,
          temperature=0.7, gen_seed=0, max_turns=499, separated=False):
    """Match: learner on seat `controlled` of every game, `opp_model` on all other
    seats. Returns learner win (1/0.5/0) per game from eng.rewards.

    Both decode with the DEPLOYMENT policy: SAMPLED at `temperature` (0.7), NOT
    greedy. Greedy argmax of the folded {HOLD|target} head is the freeze (HOLD wins
    the argmax -> barely fires); two frozen policies on the point-symmetric 2P maps
    stay symmetric to an exact ship-mass TIE (the spurious draws). Sampling fires,
    breaks symmetry, and resolves the game — matching what you actually deploy.

    Uses the SAME resign adjudication as the training collector (a game whose
    leader holds Φ0 > RESIGN_PHI for RESIGN_TURNS is decided NOW to that leader —
    validated to match the true outcome). Any game still undecided at `max_turns`
    is adjudicated by its current Φ0 leader."""
    B = len(seeds); A = players; N = B * A
    eng = BatchedEngine(seeds, players=A, device=device)
    planner = BatchedPlanner(N, players=A, device=eng.device)
    pid, game_of = _lane_layout(B, A, eng.device)
    lane_idx = torch.ones(N, dtype=torch.long, device=eng.device)   # default opp
    for b in range(B):
        lane_idx[b * A + controlled] = 0                             # learner seat
    driver = BatchedPerPlanetDriver(
        learner, planner, horizon=horizon, temperature=temperature, greedy=False,
        record=False, generator=torch.Generator(device=device).manual_seed(gen_seed),
        lane_models=[learner, opp_model], lane_model_idx=lane_idx,
        lane_greedy=torch.zeros(N, dtype=torch.bool, device=eng.device),
        separated=separated)
    # Resign bookkeeping stays ON DEVICE — no per-turn .cpu()/.numpy() (those are
    # blocking GPU->CPU syncs that idle the GPU each turn; see pp_rollout). Only the
    # while-condition reads one scalar; the rewards transfer to host once, at the end.
    resign_streak = torch.zeros(B, dtype=torch.long, device=eng.device)
    with torch.no_grad():
        turn = 0
        while not bool(eng.done.all()) and turn < max_turns:
            view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
            phi_ba = phi_lane(view, eng, pid, game_of).view(B, A)    # [B,A] device
            eng.step(driver.take_turn(view, eng, pid, game_of))
            gdone = eng.done                                         # [B] device, post-step
            decided = (phi_ba.amax(1) > RESIGN_PHI) & ~gdone
            resign_streak = torch.where(decided, resign_streak + 1,
                                        torch.zeros_like(resign_streak))
            fire = (resign_streak >= RESIGN_TURNS) & ~gdone
            if bool(fire.any()):
                _adjudicate(eng, phi_ba, fire, B, A)
            turn += 1
        if not bool(eng.done.all()):                                # cap tiebreak
            view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
            phi_ba = phi_lane(view, eng, pid, game_of).view(B, A)
            _adjudicate(eng, phi_ba, ~eng.done, B, A)
    rew = eng.rewards.cpu().numpy()                                  # [B,A] — single host transfer
    wins = []
    for b in range(B):
        r = rew[b]; mine = r[controlled]; top = r.max()
        wins.append(1.0 if (mine == top and (r == top).sum() == 1)
                    else 0.5 if mine == top else 0.0)
    return wins


def eval_vs(learner, opp_state, opp_kwargs, seeds, *, players=2, horizon=18,
            device="cpu", temperature=0.7, separated=False, max_turns=499):
    """Paired win-rate of `learner` vs the opponent policy `opp_state`, using the
    deployment (sampled, temp 0.7) decode — not greedy (see _play)."""
    opp = ArenaPerPlanetBC(**opp_kwargs).to(device).eval()
    opp.load_state_dict(opp_state)
    learner.eval()
    if players == 2:
        w0 = _play(learner, opp, seeds, 0, players=2, horizon=horizon, device=device,
                   temperature=temperature, gen_seed=0, separated=separated, max_turns=max_turns)
        w1 = _play(learner, opp, seeds, 1, players=2, horizon=horizon, device=device,
                   temperature=temperature, gen_seed=1, separated=separated, max_turns=max_turns)
        wins = w0 + w1
    else:
        wins = _play(learner, opp, seeds, 0, players=players, horizon=horizon,
                     device=device, temperature=temperature, gen_seed=0, separated=separated,
                     max_turns=max_turns)
    wr = float(np.mean(wins))
    return wr, {"n": len(wins), "wins": int(sum(w == 1 for w in wins)),
                "draws": int(sum(w == 0.5 for w in wins))}


def _play_vs_prodhigh(learner, seeds, controlled, *, players, horizon, device,
                      temperature=0.7, gen_seed=0, max_turns=499, separated=False,
                      hold_bias=0.0, collect_stats=False, fire_conf=0.0):
    """Match: learner (per-planet NN) on seat `controlled`, production_high (the
    arena BatchedPlanner == prod_high, 99.97% decision-exact) on the others.
    MONITOR ONLY — prod_high is never a training opponent.

    The learner decodes with its DEPLOYMENT policy: SAMPLED at `temperature` (the
    arena_bc_harness default 0.7), NOT greedy. Greedy argmax of this folded
    {HOLD|target} head is the documented freeze (HOLD wins the argmax -> the policy
    barely fires -> loses), which makes a greedy eval read ~5% when the real sampled
    policy is ~40-50% vs prod_high. Sampling is what you deploy, so it is what we
    measure. `gen_seed` makes the sampling reproducible across iters (comparable curve).

    Each turn we run the planner (prod_high on every seat) + the NN driver, splice
    the learner's NN moves into the controlled seat, and discard the planner there.
    The planner's per-lane commitment state is self-contained and reads the real
    engine view, so its seats play correctly even though the other seat is the NN.
    Same resign adjudication as `_play` (decisive, and stops mirror-grind games)."""
    import torch.nn.functional as F
    B = len(seeds); A = players; N = B * A
    eng = BatchedEngine(seeds, players=A, device=device)
    planner = BatchedPlanner(N, players=A, device=eng.device)
    pid, game_of = _lane_layout(B, A, eng.device)
    driver = BatchedPerPlanetDriver(
        learner, planner, horizon=horizon, temperature=temperature, greedy=False,
        record=False, generator=torch.Generator(device=device).manual_seed(gen_seed),
        separated=separated, hold_bias=hold_bias, fire_conf=fire_conf)
    # Resign bookkeeping stays ON DEVICE — no per-turn .cpu()/.numpy() (see _play).
    resign_streak = torch.zeros(B, dtype=torch.long, device=eng.device)
    # Stage capture (collect_stats): accumulate the controlled seat's ship advantage
    # ON DEVICE each LIVE turn + snapshot ship/planet/prod lead at STAGE_TURNS. One
    # host transfer at the end (the scalar .item()s below) — no per-turn sync.
    snaps = {t: None for t in STAGE_TURNS if t < max_turns}
    acc = torch.zeros(B, device=eng.device, dtype=eng.ships.dtype)
    cnt = torch.zeros(B, device=eng.device, dtype=torch.long)
    nlaunch = torch.zeros(B, device=eng.device, dtype=torch.long)   # controlled-seat launches
    with torch.no_grad():
        turn = 0
        while not bool(eng.done.all()) and turn < max_turns:
            view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
            phi_ba = phi_lane(view, eng, pid, game_of).view(B, A)        # [B,A] device
            if collect_stats:
                sh, pl, pr = _seat_totals(eng, B, A)
                live = ~eng.done
                acc += _seat_adv(sh, controlled, A) * live
                cnt += live.long()
                if turn in snaps:
                    snaps[turn] = (_seat_adv(sh, controlled, A),
                                   _seat_adv(pl, controlled, A),
                                   _seat_adv(pr, controlled, A))
            ph = planner.plan(view, pid, game_of, return_tensors=True)   # prod_high, all seats
            nn = driver.take_turn(view, eng, pid, game_of)               # learner decode, all seats
            mv = {}
            for k in ("src_pid", "angle", "ships", "valid"):
                a, b = ph[k], nn[k]
                L = max(a.shape[2], b.shape[2])
                a = F.pad(a, (0, L - a.shape[2])).clone()
                b = F.pad(b, (0, L - b.shape[2]))
                a[:, controlled, :] = b[:, controlled, :]                # learner seat = NN
                mv[k] = a
            if collect_stats:
                nlaunch += (mv["valid"][:, controlled, :].sum(1) * (~eng.done)).long()
            eng.step(mv)
            gdone = eng.done                                            # [B] device, post-step
            decided = (phi_ba.amax(1) > RESIGN_PHI) & ~gdone
            resign_streak = torch.where(decided, resign_streak + 1,
                                        torch.zeros_like(resign_streak))
            fire = (resign_streak >= RESIGN_TURNS) & ~gdone
            if bool(fire.any()):
                _adjudicate(eng, phi_ba, fire, B, A)
            turn += 1
        if not bool(eng.done.all()):                                    # cap tiebreak
            view = BatchedView(eng, horizon=planner.cfg["horizon"]).build()
            phi_ba = phi_lane(view, eng, pid, game_of).view(B, A)
            _adjudicate(eng, phi_ba, ~eng.done, B, A)
    rew = eng.rewards.cpu().numpy()                                      # [B,A] — single host transfer
    wins = []
    for b in range(B):
        r = rew[b]; mine = r[controlled]; top = r.max()
        wins.append(1.0 if (mine == top and (r == top).sum() == 1)
                    else 0.5 if mine == top else 0.0)
    if not collect_stats:
        return wins
    # Any stage turn never reached (all games ended before it) -> use the frozen
    # final state (done games stop stepping, so this is each game clamped to its end).
    if any(v is None for v in snaps.values()):
        sh, pl, pr = _seat_totals(eng, B, A)
        for t in snaps:
            if snaps[t] is None:
                snaps[t] = (_seat_adv(sh, controlled, A), _seat_adv(pl, controlled, A),
                            _seat_adv(pr, controlled, A))
    stats = {                                                            # means over games (host xfer here)
        "ship": {t: float(snaps[t][0].mean()) for t in snaps},
        "planet": {t: float(snaps[t][1].mean()) for t in snaps},
        "prod": {t: float(snaps[t][2].mean()) for t in snaps},
        "acc": float((acc / cnt.clamp(min=1)).mean()),                  # mean ship lead while live
        "launch_pt": float((nlaunch.float() / cnt.clamp(min=1)).mean()),  # launches/turn (gate effect)
    }
    return wins, stats


def _merge_stage(stats_list):
    """Average the per-side stage dicts (same game count per side)."""
    ss = [s for s in stats_list if s]
    if not ss:
        return None
    out = {"acc": sum(s["acc"] for s in ss) / len(ss),
           "launch_pt": sum(s["launch_pt"] for s in ss) / len(ss)}
    for key in ("ship", "planet", "prod"):
        turns = ss[0][key].keys()
        out[key] = {t: sum(s[key][t] for s in ss) / len(ss) for t in turns}
    return out


def eval_vs_prodhigh(learner, seeds, *, players=2, horizon=18, device="cpu",
                     temperature=0.7, separated=False, hold_bias=0.0, max_turns=499,
                     collect_stats=False, fire_conf=0.0):
    """Paired win-rate of the learner vs production_high (the arena planner), using
    the DEPLOYMENT decode (sampled at `temperature`, not greedy — see _play_vs_prodhigh).
    The training-progress BENCHMARK: prod_high is a fixed strong reference we read
    every few iters WITHOUT training against it (the harmful thing is *training* on a
    static opponent, not *measuring* against one)."""
    learner.eval()
    stage_parts = []

    def _leg(controlled, gen_seed):
        r = _play_vs_prodhigh(learner, seeds, controlled, players=players, horizon=horizon,
                              device=device, temperature=temperature, gen_seed=gen_seed,
                              separated=separated, hold_bias=hold_bias, max_turns=max_turns,
                              collect_stats=collect_stats, fire_conf=fire_conf)
        if collect_stats:
            w, s = r
            stage_parts.append(s)
            return w
        return r

    if players == 2:
        wins = _leg(0, 0) + _leg(1, 1)
    else:
        wins = _leg(0, 0)
    wr = float(np.mean(wins))
    out = {"n": len(wins), "wins": int(sum(w == 1 for w in wins)),
           "draws": int(sum(w == 0.5 for w in wins))}
    if collect_stats:
        out["stage"] = _merge_stage(stage_parts)
    return wr, out
