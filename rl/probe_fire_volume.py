"""Firing-volume probe: does the BC under-commit force per target?

The source-substitution A/B ruled out *which planet* fires; the strength cliff
(34%->1% from 600@0.5->0.75) says the BC loses the EXCHANGES. This instruments
what it actually sends: per launch, per target, per turn -- and crucially send vs
capture_need (the arrival-time ships needed to take the target). It reads the
masker's confirmed launches (bc.act stats["confirmed"] = (src,tgt,send,angle,eta))
so it sees exactly what the env will fire.

Key questions it answers:
  - ships/launch and launches/turn (the magnitude, not just the count);
  - per-launch send >= capture_need? (% "solo-sufficient" -- a single launch that
    can actually take the target);
  - per (turn,target): how often does a target get >1 source (coordination), and
    does the COMBINED send meet need? (single-source-insufficient-but-combined-ok
    = the policy needs coordination it may not be doing);
  - ships committed/turn vs available (is it hoarding force?).

Run:  python -m rl.probe_fire_volume --ckpt rl/checkpoints/bc_winning_planet_attn.pt \
          --opp 600 --strength 0.75 --games 30
"""
import argparse
from collections import defaultdict

import numpy as np

from .env import OrbitWarsEnv
from .masks import capture_need
from .opponents import static_opponent
from .policies import bc
from .stop_gate import load_stop_gate


def _accumulate(po, launches, agg):
    """Fold one seat-turn's confirmed launches into the running aggregates.

    `launches` items are (src_id, tgt_id, send, angle, eta) from masker.launches;
    `po.gs` is the GameState the decode saw, so capture_need is the need the
    policy was deciding against."""
    gs = po.gs
    if launches:
        agg["launch_turns"] += 1
    # available ships this seat had to spend (sum over my planets)
    avail = sum(int(p.ships) for p in gs.my_planets)
    committed = sum(int(s) for _, _, s, _, _ in launches)
    agg["avail_per_turn"].append(avail)
    agg["committed_per_turn"].append(committed)
    agg["launches_per_turn"].append(len(launches))

    by_target = defaultdict(list)            # tgt_id -> [send, ...]
    for src_id, tgt_id, send, _, _ in launches:
        src = gs.planet_by_id.get(src_id)
        tgt = gs.planet_by_id.get(tgt_id)
        if src is None or tgt is None:
            continue
        need = capture_need(gs, src, tgt)
        agg["ships_per_launch"].append(int(send))
        agg["send_over_need"].append(send / need if need > 0 else float("inf"))
        agg["solo_sufficient"].append(1 if send >= need else 0)
        by_target[tgt_id].append((int(send), need))

    for tgt_id, sends in by_target.items():
        total = sum(s for s, _ in sends)
        need = max(n for _, n in sends)      # need is ~same per target; take max
        n_src = len(sends)
        agg["target_turns"] += 1
        agg["sources_per_target"].append(n_src)
        if n_src > 1:
            agg["multi_source_target_turns"] += 1
        agg["combined_meets_need"].append(1 if total >= need else 0)
        # the interesting cell: NO single source met need, but combined did
        if all(s < need for s, _ in sends) and total >= need:
            agg["needs_coordination"] += 1


def run(ckpt, opp, strength, games, seed0, selfplay=False, device="cpu",
        stop_gate_path=None, stop_gate_threshold=None):
    model, _ = bc.load(ckpt, device)
    stop_gate = load_stop_gate(stop_gate_path) if stop_gate_path else None
    agg = defaultdict(list)
    for k in ("launch_turns", "target_turns", "multi_source_target_turns",
              "needs_coordination"):
        agg[k] = 0
    agg["term_counts"] = defaultdict(int)
    if selfplay:
        env = OrbitWarsEnv(num_agents=2, controlled=(0, 1))
    else:
        env = OrbitWarsEnv(num_agents=2, controlled=(0,))
    for i in range(games):
        if not selfplay:
            env.opponents = {1: static_opponent(opp, strength)}
        obs = env.reset(seed=seed0 + i)
        rng = np.random.default_rng(seed0 + i)
        done = False
        while not done:
            acts = {}
            for seat, po in obs.items():
                stats = {}
                acts[seat] = bc.act(po, model, device=device, greedy=False, rng=rng,
                                    source_mode="head", stats=stats,
                                    stop_gate=stop_gate,
                                    stop_gate_threshold=stop_gate_threshold)
                if seat == 0:                       # measure seat 0 only (consistent)
                    agg["term_counts"][stats.get("term", "?")] += 1
                    agg["gate_launch_probs"].extend(
                        stats.get("gate_launch_probs", []))
                    _accumulate(po, stats.get("confirmed", []), agg)
            obs, _, done, _ = env.step(acts)
    return agg


def _pct(xs):
    return 100.0 * float(np.mean(xs)) if xs else float("nan")


def report(agg, label):
    spl = np.array(agg["ships_per_launch"], dtype=float)
    son = np.array([x for x in agg["send_over_need"] if np.isfinite(x)], dtype=float)
    avail = np.array(agg["avail_per_turn"], dtype=float)
    comm = np.array(agg["committed_per_turn"], dtype=float)
    lpt = np.array(agg["launches_per_turn"], dtype=float)
    print(f"\n===== {label} =====")
    print(f"launches/turn: mean={lpt.mean():.2f} (over all turns); "
          f"launch-turns={agg['launch_turns']}, total launches={int(lpt.sum())}")
    if agg.get("term_counts"):
        terms = " ".join(f"{k}={v}" for k, v in sorted(agg["term_counts"].items()))
        print(f"terms: {terms}")
    if agg.get("gate_launch_probs"):
        gp = np.array(agg["gate_launch_probs"], dtype=float)
        print(f"gate P(launch): mean={gp.mean():.3f} median={np.median(gp):.3f} "
              f"p10={np.percentile(gp,10):.3f} p90={np.percentile(gp,90):.3f}")
    if spl.size:
        print(f"ships/launch:  mean={spl.mean():.1f} median={np.median(spl):.0f} "
              f"p10={np.percentile(spl,10):.0f} p90={np.percentile(spl,90):.0f}")
    if son.size:
        print(f"send/need:     mean={son.mean():.2f} median={np.median(son):.2f}  "
              f"solo-sufficient (send>=need)={_pct(agg['solo_sufficient']):.0f}%")
    else:
        print("send/need:     n/a (no confirmed launches)")
    print(f"committed/turn: mean={comm.mean():.1f}  available/turn mean={avail.mean():.1f}  "
          f"commit-rate={100*comm.sum()/max(1,avail.sum()):.0f}%")
    tt = agg["target_turns"]
    if tt:
        print(f"per (turn,target): n={tt}  multi-source={100*agg['multi_source_target_turns']/tt:.0f}%  "
              f"combined-meets-need={_pct(agg['combined_meets_need']):.0f}%  "
              f"needs-coordination(no solo, combined ok)={100*agg['needs_coordination']/tt:.1f}%")


def main():
    ap = argparse.ArgumentParser(description="BC firing-volume probe")
    ap.add_argument("--ckpt", default="rl/checkpoints/bc_winning_planet_attn.pt")
    ap.add_argument("--opp", type=int, default=600)
    ap.add_argument("--strength", type=float, default=0.75)
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--seed0", type=int, default=710_000_001)
    ap.add_argument("--selfplay", action="store_true",
                    help="self-play (both seats the BC) instead of vs heuristic")
    ap.add_argument("--stop-gate", default=None,
                    help="joblib tree gate from rl.train_stop_gate; overrides only STOP")
    ap.add_argument("--stop-gate-threshold", type=float, default=None,
                    help="deterministic tree gate: launch when P(launch) >= threshold")
    args = ap.parse_args()
    label = ("selfplay" if args.selfplay
             else f"vs heuristic_{args.opp}@{args.strength}")
    print(f"ckpt={args.ckpt}  {label}  games={args.games} "
          f"stop_gate={args.stop_gate} stop_gate_threshold={args.stop_gate_threshold}")
    agg = run(args.ckpt, args.opp, args.strength, args.games, args.seed0,
              selfplay=args.selfplay, stop_gate_path=args.stop_gate,
              stop_gate_threshold=args.stop_gate_threshold)
    report(agg, label)


if __name__ == "__main__":
    main()
