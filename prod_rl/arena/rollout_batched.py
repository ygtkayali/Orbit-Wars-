"""V4.0: batched scripted rollout over the arena (engine + planner).

Drives B games to termination with the batched planner playing every seat, as
N = B x seats lanes advanced by a single ``BatchedPlanner.plan`` call per turn
(the planner is stateful per lane — objective hysteresis — so one instance is
kept for the whole rollout). This is the fast replacement for the one-game-per-
process kaggle path in ``prod_rl/rollout.py``.

Optional ``score_adjust`` / ``select_fn`` hooks are threaded straight through to
the planner so later V4 milestones (policy re-ranking, TurnRecords) can plug in
without changing the loop.

Run (speed benchmark):
    python -m prod_rl.arena.rollout_batched --games 40 --players 2
    python -m prod_rl.arena.rollout_batched --games 40 --players 4 --max-turns 200
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch

from .engine import BatchedEngine
from .movement_view import BatchedView
from .planner_batch import BatchedPlanner


@dataclass
class BatchedRollout:
    rewards: torch.Tensor      # [B, players] terminal reward (0 where truncated)
    done: torch.Tensor         # [B] bool — reached termination
    turns: int                 # env steps advanced
    seat_turns: int            # decision evaluations = turns * B * players (live)
    seconds: float


def _lane_layout(B: int, players: int, device):
    """N = B*players lanes in game-major order; lane = b*players + p."""
    pid = torch.arange(players, device=device).repeat(B)
    game_of = torch.arange(B, device=device).repeat_interleave(players)
    return pid, game_of


def run_selfplay(seeds, *, players: int = 2, max_turns: int | None = None,
                 device: str = "cpu", score_adjust=None, select_fn=None,
                 verbose: bool = False) -> BatchedRollout:
    B = len(seeds)
    eng = BatchedEngine(seeds, players=players, device=device)
    planner = BatchedPlanner(B * players, players=players, device=device)
    horizon = planner.cfg["horizon"]
    pid, game_of = _lane_layout(B, players, eng.device)

    t0 = time.perf_counter()
    turns = 0
    seat_turns = 0
    while not bool(eng.done.all()) and (max_turns is None or turns < max_turns):
        view = BatchedView(eng, horizon=horizon).build()
        flat = planner.plan(view, pid, game_of,
                            score_adjust=score_adjust, select_fn=select_fn,
                            return_tensors=True)
        eng.step(flat)
        seat_turns += int((~eng.done).sum()) * players + players  # live before step
        turns += 1
        if verbose and turns % 50 == 0:
            print(f"  turn {turns}: {int(eng.done.sum())}/{B} games done", flush=True)
    secs = time.perf_counter() - t0
    return BatchedRollout(rewards=eng.rewards.clone(), done=eng.done.clone(),
                          turns=turns, seat_turns=seat_turns, seconds=secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=555_000)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(torch.get_num_threads())

    seeds = [args.seed0 + i for i in range(args.games)]
    roll = run_selfplay(seeds, players=args.players, max_turns=args.max_turns,
                        device=args.device, verbose=True)

    n_done = int(roll.done.sum())
    p0_wins = int((roll.rewards[:, 0] > 0).sum())
    gt_per_s = (roll.turns * args.games) / roll.seconds
    print(f"\n{args.games} games x {args.players}p, {roll.turns} turns "
          f"({n_done}/{args.games} terminated) in {roll.seconds:.2f}s")
    print(f"  speed: {gt_per_s:.0f} game-turns/s  "
          f"({roll.seat_turns / roll.seconds:.0f} seat-turns/s)")
    print(f"  seat-0 wins (of terminated): {p0_wins}/{n_done}")
    print(f"  baseline (kaggle single-game): ~24 turns/s single-threaded")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# V4.3: batched episode collection for PPO (per-lane Episode objects)
# ---------------------------------------------------------------------------

def _cf_to_numpy(cf):
    """Batched critic_features dict [N,...] -> numpy (one bulk D2H, no per-lane copy)."""
    return {"planets": cf["planets"].cpu().numpy().astype("float32"),
            "planet_mask": cf["planet_mask"].cpu().numpy(),
            "glob": cf["glob"].cpu().numpy().astype("float32")}


def _run_and_build(eng, planner, driver, pid, game_of, seeds, players, max_turns,
                   record_mask, opp_labels):
    """Shared rollout loop + per-lane Episode assembly (learner lanes only).

    All per-turn tensors are moved to host in bulk (one D2H per turn, not per
    lane/iteration) so the Episode assembly is pure-numpy with no device syncs —
    critical on CUDA where each .item()/.cpu() is a stall. Per-record policy
    tensors (features/base_score/masks) stay on-device for the PPO recompute.
    """
    import numpy as np
    from ..constants import GAMMA
    from prod_rl.archive.residual.driver import TurnRecord
    from prod_rl.archive.residual.rollout import Episode
    from .rewards_batched import critic_features, phi_lane

    A = players; N = pid.shape[0]
    H = planner.cfg["horizon"]
    # per-turn host-side bookkeeping (numpy); device policy tensors kept in records
    cf_np = []; phi_np = []; live_np = []; done_np = []
    turn = 0
    while not bool(eng.done.all()) and (max_turns is None or turn < max_turns):
        view = BatchedView(eng, horizon=H).build()
        cf_np.append(_cf_to_numpy(critic_features(view, eng, pid, game_of)))
        phi_np.append(phi_lane(view, eng, pid, game_of).cpu().numpy())
        live_np.append((~eng.done)[game_of].cpu().numpy())
        flat = planner.plan(view, pid, game_of, score_adjust=driver.score_adjust,
                            select_fn=driver.select_fn, return_tensors=True)
        driver.take_turn_record()
        eng.step(flat)
        done_np.append(eng.done[game_of].cpu().numpy())
        turn += 1
    n_turns = turn
    view = BatchedView(eng, horizon=H).build()
    final_cf = _cf_to_numpy(critic_features(view, eng, pid, game_of))
    phi_np.append(phi_lane(view, eng, pid, game_of).cpu().numpy())   # index n_turns

    term_np = eng.rewards[game_of, pid].cpu().numpy()      # [N] ±1 (0 if truncated)
    gdone_np = eng.done[game_of].cpu().numpy()
    rmask_np = record_mask.cpu().numpy()
    pid_np = pid.cpu().numpy()
    # bulk-host the per-iteration selection bookkeeping (one D2H per turn)
    rec_active = [torch.stack(bt.active).cpu().numpy() for bt in driver.records]    # T x [W,N]
    rec_actions = [torch.stack(bt.actions).cpu().numpy() for bt in driver.records]  # T x [W,N]
    rec_logp = [torch.stack(bt.logprobs).cpu().numpy() for bt in driver.records]    # T x [W,N]

    episodes = []
    for n in range(N):
        if not rmask_np[n]:
            continue
        locals_t = np.nonzero([lv[n] for lv in live_np])[0]
        if locals_t.size == 0:
            continue
        rewards = np.zeros(locals_t.size, dtype=np.float32)
        crows = []; recs = []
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
            aw = rec_active[t][:, n]
            idx = np.nonzero(aw)[0]
            if idx.size:
                bt = driver.records[t]
                masks = [bt.masks[int(w)][n] for w in idx]
                acts = [int(rec_actions[t][int(w), n]) for w in idx]
                lps = [float(rec_logp[t][int(w), n]) for w in idx]
                recs.append(TurnRecord(turn=li, features=bt.features[n],
                                       base_score=bt.base_score[n],
                                       masks=masks, actions=acts, logprobs=lps))
        terminal = bool(gdone_np[n])
        episodes.append(Episode(
            records=recs, critic_rows=crows, rewards=rewards, terminal=terminal,
            terminal_reward=float(term_np[n]) if terminal else 0.0,
            turns=int(locals_t.size), opponent=opp_labels[n], controlled=int(pid_np[n]),
            seed=int(seeds[n // A]),
            bootstrap_row=(None if terminal else {k: final_cf[k][n] for k in final_cf}),
            players=A))
    return episodes


def collect_arena_episodes(model, seeds, *, players=2, temperature, greedy=False,
                           max_turns=None, stage_targets=0, generator=None,
                           device="cpu"):
    """Self-play batched rollout -> list[Episode] (one per lane = game x seat).

    All seats run the sampled learner; PBRS shaped reward (Φ0) + real terminal
    ±1; truncation bootstraps from the final critic features. Reuses the
    single-game Episode/TurnRecord dataclasses so ppo_update/episode_gae are
    unchanged.
    """
    from .driver_batched import BatchedResidualDriver
    B = len(seeds); A = players; N = B * A
    eng = BatchedEngine(seeds, players=A, device=device)
    planner = BatchedPlanner(N, players=A, device=eng.device,
                             stage_targets=stage_targets)
    driver = BatchedResidualDriver(model, temperature=temperature, greedy=greedy,
                                   generator=generator)
    pid, game_of = _lane_layout(B, A, eng.device)
    record_mask = torch.ones(N, dtype=torch.bool, device=eng.device)
    return _run_and_build(eng, planner, driver, pid, game_of, seeds, A, max_turns,
                          record_mask, ["self"] * N)


def collect_league_episodes(model, seeds, specs_per_game, controlled_per_game, *,
                            players=2, temperature, max_turns=None,
                            stage_targets=0, generator=None, device="cpu"):
    """League batched rollout: learner on the controlled seat of each game,
    pool opponents (script_sampled / snapshot) on the others. One planner call
    per turn routes residual/stop/tau/greedy per lane. Episodes are built only
    for the learner (controlled) lanes.

    NOTE: stage_targets is planner-wide (shared candidate set), so anchor lanes
    also see the staging menu; STAGE_SCORE_HANDICAP makes a zero-residual
    anchor's staging picks ~e^-12 at anchor_tau, so this matches the single-game
    'anchor without staging' to negligible probability.
    """
    from prod_rl.archive.residual.policy import ResidualScorer
    from .driver_batched import BatchedResidualDriver
    B = len(seeds); A = players; N = B * A
    eng = BatchedEngine(seeds, players=A, device=device)
    planner = BatchedPlanner(N, players=A, device=eng.device,
                             stage_targets=stage_targets)
    pid, game_of = _lane_layout(B, A, eng.device)

    models = [model]                       # idx 0 = learner
    none_idx = None
    lane_idx = torch.zeros(N, dtype=torch.long, device=eng.device)
    lane_tau = torch.full((N,), float(temperature), device=eng.device)
    lane_greedy = torch.zeros(N, dtype=torch.bool, device=eng.device)
    record_mask = torch.zeros(N, dtype=torch.bool, device=eng.device)
    opp_labels = ["self"] * N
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
            if kind == "script_sampled":
                if none_idx is None:
                    models.append(None); none_idx = len(models) - 1
                lane_idx[n] = none_idx
                lane_tau[n] = float(payload["tau"])
            elif kind == "snapshot":
                sm = ResidualScorer().to(eng.device)
                sm.load_state_dict(payload); sm.eval()
                models.append(sm); lane_idx[n] = len(models) - 1
                lane_greedy[n] = True
            else:
                raise ValueError(f"arena league: unsupported opponent {kind}")
    driver = BatchedResidualDriver(model, temperature=temperature, generator=generator,
                                   lane_models=models, lane_model_idx=lane_idx,
                                   lane_tau=lane_tau, lane_greedy=lane_greedy)
    return _run_and_build(eng, planner, driver, pid, game_of, seeds, A, max_turns,
                          record_mask, opp_labels)
