"""Step-0 baseline snapshot of the current BC actor (Path A target-first BC).

Pins the *before* state so each later target-first change is judged against a
fixed, reproducible reference. Captures the three signals Path A gates on:

  1. Imitation -- per-head accuracy + joint exact on the held-out split (read
     from the checkpoint's stored `test_metrics`; the BC train split is fixed, so
     these are reproducible without re-touching the dataset cache).
  2. Coherence -- a greedy AND a sampled play trace vs full main_agent: launches
     per turn, amount-bucket histogram (the "fires 1s" / degenerate-amount watch),
     and per-turn termination reasons. This is the thing greedy decode failed.
  3. Real gate -- paired-seed win-rate + Wilson CI vs full-strength main_agent and
     new_agent (reuses `eval_heldout.evaluate`; the learner is the raw BCPolicy --
     `policy.act(collect=False)` never calls the critic, so no value net is needed).

The current BC (`rl/offline/bc_winning_2p.pt`, the ~competition-logs clone) reads
exact ~0.43 with source ~0.55 the binding head -- the lever Path A target-first
conditioning aims to move.

Run:  python -m rl.bc_baseline --ckpt rl/offline/bc_winning_2p.pt --seeds 25 \
          [--trace-games 4] [--out rl/checkpoints/bc_winning_2p_baseline.json]
"""
import argparse
import json
import pathlib

import numpy as np

from . import config
from . import eval_heldout
from .env import OrbitWarsEnv
from .policies import bc as bc_policy


_IMITATION_KEYS = ("stop_acc", "source_acc", "target_acc", "amount_acc",
                   "launch_exact", "launch_total", "stop_total")


def imitation_snapshot(ckpt):
    """Per-head acc + exact from the checkpoint's stored held-out test metrics."""
    test = ckpt.get("test_metrics") or {}
    train = ckpt.get("train_metrics") or {}
    out = {"buckets": list(ckpt.get("amount_buckets", ())),
           "agent": ckpt.get("agent"), "winning_only": ckpt.get("winning_only")}
    for split, m in (("test", test), ("train", train)):
        out[split] = {k: m.get(k) for k in _IMITATION_KEYS if k in m}
        if "phase_target_acc" in m:
            out[split]["phase_target_acc"] = m["phase_target_acc"]
    return out


def _coherence_game(env, learner, learner_seat, opp_fn, seed, device,
                    max_launches, greedy, rng, agg):
    """Play one game; fold per-turn decode stats into `agg` (in place)."""
    env.opponents = {1 - learner_seat: opp_fn}
    obs = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        stats = {}
        action = bc_policy.act(obs[learner_seat], learner, device=device,
                               greedy=greedy, rng=rng, max_launches=max_launches,
                               stats=stats)
        agg["turns"] += 1
        agg["launches_per_turn"].append(len(action))
        agg["term"][stats["term"]] = agg["term"].get(stats["term"], 0) + 1
        agg["rejects"] += stats.get("rejects", 0)
        if stats.get("stop_probs"):
            agg["stop_prob_sum"] += float(np.mean(stats["stop_probs"]))
            agg["stop_prob_n"] += 1
        for tok in action:
            agg["amount_hist"][int(tok.amount_bucket)] = \
                agg["amount_hist"].get(int(tok.amount_bucket), 0) + 1
        obs, _, done, info = env.step({learner_seat: action})
    tr = info["terminal_reward"][learner_seat]
    agg["outcomes"].append(1.0 if tr > 0 else (0.5 if tr == 0 else 0.0))


def coherence_snapshot(learner, opp_name, n_games, device, max_launches,
                       buckets, seed_min):
    """Greedy + sampled decode traces vs `opp_name` over `n_games` paired seeds."""
    make_opp = eval_heldout._opponent_factory(opp_name)
    envs = {st: OrbitWarsEnv(num_agents=2, controlled=(st,), horizon=None)
            for st in (0, 1)}
    out = {}
    for mode, greedy in (("greedy", True), ("sampled", False)):
        rng = np.random.default_rng(12345)
        agg = {"turns": 0, "launches_per_turn": [], "term": {}, "rejects": 0,
               "amount_hist": {}, "stop_prob_sum": 0.0, "stop_prob_n": 0,
               "outcomes": []}
        for i in range(n_games):
            seed = seed_min + i
            for st in (0, 1):
                _coherence_game(envs[st], learner, st, make_opp(), seed, device,
                                max_launches, greedy, rng, agg)
        lpt = np.asarray(agg["launches_per_turn"], dtype=np.float64)
        hist = {(buckets[k] if k < len(buckets) else str(k)): v
                for k, v in sorted(agg["amount_hist"].items())}
        out[mode] = {
            "games": n_games * 2, "turns": agg["turns"],
            "launches_per_turn": {
                "mean": float(lpt.mean()) if lpt.size else 0.0,
                "p50": float(np.percentile(lpt, 50)) if lpt.size else 0.0,
                "p90": float(np.percentile(lpt, 90)) if lpt.size else 0.0,
                "max": int(lpt.max()) if lpt.size else 0,
                "zero_frac": float((lpt == 0).mean()) if lpt.size else 0.0,
            },
            "amount_hist": hist,
            "term_reasons": agg["term"],
            "rejects": agg["rejects"],
            "mean_stop_prob": (agg["stop_prob_sum"] / agg["stop_prob_n"]
                               if agg["stop_prob_n"] else float("nan")),
            "win_rate": float(np.mean(agg["outcomes"])) if agg["outcomes"] else 0.0,
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Step-0 BC baseline snapshot")
    ap.add_argument("--ckpt", default="rl/offline/bc_winning_2p.pt")
    ap.add_argument("--opponents", default="main_agent,new_agent")
    ap.add_argument("--seeds", type=int, default=25,
                    help="distinct held-out seeds for the win-rate gate (x2 seats)")
    ap.add_argument("--trace-games", type=int, default=4,
                    help="paired seeds for the greedy/sampled coherence trace")
    ap.add_argument("--trace-opp", default="main_agent")
    ap.add_argument("--seed-min", type=int, default=config.EVAL_SEED_MIN)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-launches", type=int, default=config.K_MAX_LAUNCHES)
    ap.add_argument("--out", default="rl/checkpoints/bc_winning_2p_baseline.json")
    args = ap.parse_args()

    learner, ckpt = bc_policy.load(args.ckpt, device=args.device)
    buckets = list(ckpt.get("amount_buckets", ()))
    opponents = [o for o in args.opponents.split(",") if o.strip()]

    imitation = imitation_snapshot(ckpt)
    print(f"[baseline] ckpt={args.ckpt} hidden={ckpt.get('hidden')} "
          f"agent={imitation['agent']} winning_only={imitation['winning_only']}")
    t = imitation.get("test", {})
    print(f"[imitation/test] stop={t.get('stop_acc'):.3f} src={t.get('source_acc'):.3f} "
          f"tgt={t.get('target_acc'):.3f} amt={t.get('amount_acc'):.3f} "
          f"exact={t.get('launch_exact'):.3f} (n_launch={t.get('launch_total')})")

    print(f"[coherence] greedy+sampled vs {args.trace_opp}, "
          f"{args.trace_games} paired seeds ...", flush=True)
    coherence = coherence_snapshot(learner, args.trace_opp, args.trace_games,
                                   args.device, args.max_launches, buckets,
                                   args.seed_min)
    for mode, c in coherence.items():
        lpt = c["launches_per_turn"]
        print(f"  [{mode}] launches/turn mean={lpt['mean']:.2f} p50={lpt['p50']:.0f} "
              f"p90={lpt['p90']:.0f} max={lpt['max']} zero={lpt['zero_frac']:.2f} | "
              f"amount_hist={c['amount_hist']} | term={c['term_reasons']} | "
              f"wr={c['win_rate']:.2f}")

    print(f"[win-rate] paired vs {opponents}, {args.seeds} seeds (x2 seats) ...",
          flush=True)
    stats = eval_heldout.evaluate(learner, opponents, args.seeds,
                                  device=args.device, max_launches=args.max_launches,
                                  seed_min=args.seed_min)
    winrate = {}
    for name, st in stats.items():
        lo, hi = st["ci95"]
        winrate[name] = {"win_rate": st["win_rate"], "ci95": [lo, hi],
                         "wins": st["wins"], "draws": st["draws"],
                         "losses": st["losses"], "games": st["games"]}
        print(f"  {name:>10}: win_rate={st['win_rate']:.3f} [{lo:.3f}, {hi:.3f}] "
              f"(W{st['wins']}/D{st['draws']}/L{st['losses']} of {st['games']})")

    snapshot = {
        "ckpt": args.ckpt, "hidden": ckpt.get("hidden"),
        "config": {"seeds": args.seeds, "trace_games": args.trace_games,
                   "trace_opp": args.trace_opp, "seed_min": args.seed_min,
                   "max_launches": args.max_launches, "opponents": opponents},
        "imitation": imitation, "coherence": coherence, "win_rate": winrate,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, indent=2))
    print(f"\nsaved baseline -> {out_path}")


if __name__ == "__main__":
    main()
