"""Source-substitution A/B: does the BC source head actually cost games?

Held-out source accuracy (~53% top-1, ~77% top-3) can't say whether picking the
wrong source LOSES games -- only closed-loop play can. This plays a BC checkpoint
vs a Static-League heuristic over a fixed seed band under three source modes and
reports win/draw/loss:

  - head : the trained source head (today's behavior)
  - det  : ignore the head, fire from the max-available legal source
  - top3 : the head's top-3 legal sources, re-ranked by available ships

Read the deltas:
  - det/top3 >> head  -> the source head is costing games; fixing/removing it (or
                         a deterministic re-rank, if top3 wins) is worth it.
  - all ~ equal       -> source selection is NOT the win bottleneck; stop chasing
                         it and look at target/coordination/closed-loop shift.

The opponent seat is a fresh leak-safe Static-League agent per game (re-exec), the
learner seat is the BC policy decoded greedily so the source choice -- the thing
under test -- is the deterministic top-1 (head) vs the substitution.

Run:  python -m rl.probe_source_ab --ckpt rl/checkpoints/bc_winning_planet_attn.pt \
          --tier 600 --strength 1.0 --games 80
"""
import argparse
from collections import defaultdict

import numpy as np

from .env import OrbitWarsEnv
from .opponents import static_opponent
from .policies import bc
from .stop_gate import load_stop_gate

MODES = ("head", "det", "top3")


def play_mode(model, mode, n_games, tier, strength, seed0, learner_seat=0,
              greedy=False, device="cpu", stop_gate=None,
              stop_gate_threshold=None):
    """Play `n_games` of the BC policy (source `mode`) vs heuristic_<tier>@strength.

    One env reused across games; a FRESH static agent per game (leak-safe re-exec,
    as in opponents.static_opponent). Full games (no horizon) so every game ends in
    a real terminal reward. Returns (wins, draws, losses, played, mean_turns)."""
    opp_seat = 1 - learner_seat
    env = OrbitWarsEnv(num_agents=2, controlled=(learner_seat,))
    wins = draws = losses = played = 0
    total_turns = 0
    term_counts = defaultdict(int)
    gate_launch_probs = []
    for i in range(n_games):
        env.opponents = {opp_seat: static_opponent(tier, strength)}   # fresh per game
        obs = env.reset(seed=seed0 + i)
        rng = np.random.default_rng(seed0 + i)
        done, info, turns = False, {}, 0
        while not done:
            stats = {}
            action = bc.act(obs[learner_seat], model, device=device, greedy=greedy,
                            rng=rng, source_mode=mode, stats=stats,
                            stop_gate=stop_gate,
                            stop_gate_threshold=stop_gate_threshold)
            term_counts[stats.get("term", "?")] += 1
            gate_launch_probs.extend(stats.get("gate_launch_probs", []))
            obs, _, done, info = env.step({learner_seat: action})
            turns += 1
        if info.get("truncated"):
            continue                                                  # no terminal -> skip
        tr = float(info["terminal_reward"][learner_seat])
        played += 1
        total_turns += turns
        if tr > 0:
            wins += 1
        elif tr < 0:
            losses += 1
        else:
            draws += 1
    mean_turns = (total_turns / played) if played else float("nan")
    return wins, draws, losses, played, mean_turns, dict(term_counts), gate_launch_probs


def main():
    ap = argparse.ArgumentParser(description="BC source-substitution A/B")
    ap.add_argument("--ckpt", default="rl/checkpoints/bc_winning_planet_attn.pt")
    ap.add_argument("--tier", type=int, default=600)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--games", type=int, default=80)
    ap.add_argument("--seed0", type=int, default=700_000_001,
                    help="seed band start (held-out by default)")
    ap.add_argument("--greedy", action="store_true",
                    help="argmax heads instead of sampling. NB: greedy makes the BC "
                         "stop before launching (degenerate) -- default is sampling, "
                         "which is how the league actually runs the policy.")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--stop-gate", default=None,
                    help="joblib tree gate from rl.train_stop_gate; overrides only STOP")
    ap.add_argument("--stop-gate-threshold", type=float, default=None,
                    help="deterministic tree gate: launch when P(launch) >= threshold")
    args = ap.parse_args()

    model, ckpt = bc.load(args.ckpt)
    stop_gate = load_stop_gate(args.stop_gate) if args.stop_gate else None
    cfg = (f"h{ckpt.get('hidden')} inb={ckpt.get('target_inbound')} "
           f"attn={ckpt.get('planet_attn')} win={ckpt.get('winning_only')}")
    print(f"ckpt={args.ckpt} [{cfg}]")
    print(f"opp=heuristic_{args.tier}@{args.strength} games={args.games} "
          f"seed0={args.seed0} decode={'greedy' if args.greedy else 'sample'} "
          f"stop_gate={args.stop_gate} "
          f"stop_gate_threshold={args.stop_gate_threshold}\n")
    print(f"{'mode':6s} {'win%':>7s} {'draw%':>7s} {'loss%':>7s} {'played':>7s} {'turns':>7s}")
    for mode in args.modes.split(","):
        w, d, l, n, mt, terms, gate_ps = play_mode(
            model, mode, args.games, args.tier, args.strength, args.seed0,
            greedy=args.greedy, stop_gate=stop_gate,
            stop_gate_threshold=args.stop_gate_threshold)
        denom = max(1, n)
        print(f"{mode:6s} {100*w/denom:7.1f} {100*d/denom:7.1f} {100*l/denom:7.1f} "
              f"{n:7d} {mt:7.1f}")
        if terms:
            term_bits = " ".join(f"{k}={v}" for k, v in sorted(terms.items()))
            print(f"  terms: {term_bits}")
        if gate_ps:
            gp = np.array(gate_ps, dtype=float)
            print(f"  gate P(launch): mean={gp.mean():.3f} median={np.median(gp):.3f} "
                  f"p10={np.percentile(gp,10):.3f} p90={np.percentile(gp,90):.3f}")


if __name__ == "__main__":
    main()
