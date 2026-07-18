"""The decisive compass test: rank RL checkpoints by robustness vs a DIVERSE opponent
panel (the Agents/ rule-based dataset), scored on the real Kaggle metric.

The whole arc concluded the bottleneck was the opponent DISTRIBUTION — and proxies for
one (BC-opponent, z-conditioning, V-as-compass, BC-likelihood) all failed. The Agents/
dataset is the first actual diverse field we have. Here we play each checkpoint vs the
panel in the REAL orbit_wars kaggle env (winner = higher final reward = the ship+planet
competition metric) and rank by mean + worst-opponent win-rate.

THE VERDICT: does this rank `bcopp39` (the worst-ever submission) LAST and the clone on
top? If yes, win-vs-panel is a faithful compass (and a training field). HONEST CAVEAT:
the panel's own authors found their internal round-robin ELO does NOT predict publicScore
(a weak/correlated pool, mostly top-1 forks) — so this may inherit the same problem. The
test tells us which world we're in.

Run:
  python -m prod_rl.panel_eval --games 1            # 1 game/seat (2/pairing), fast
  python -m prod_rl.panel_eval --games 3 --panel-limit 12
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from kaggle_environments import make
from prod_bc import arena_submission

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_panel_agent(path):
    spec = importlib.util.spec_from_file_location(f"panel_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.agent


def discover_panel(agents_root, per_family=1):
    """One (or more) loadable `def agent(obs)` representative PER FAMILY directory, so the
    panel spans lineages (different styles), not many near-clones of one family."""
    panel = []
    for fam in sorted(os.listdir(agents_root)):
        fdir = os.path.join(agents_root, fam)
        if not os.path.isdir(fdir):
            continue
        got = 0
        for dirpath, _dn, files in os.walk(fdir):
            for fn in sorted(files):
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if "def agent(obs" not in open(p, encoding="utf-8", errors="ignore").read():
                        continue
                    ag = _load_panel_agent(p)
                except Exception as e:
                    print(f"  skip {os.path.relpath(p, agents_root)}: {type(e).__name__}", flush=True)
                    continue
                panel.append((f"{fam}/{fn[:-3]}", ag))
                got += 1
                if got >= per_family:
                    break
            if got >= per_family:
                break
    return panel


def _winner(final):
    r0, r1 = final[0].reward, final[1].reward
    if r0 is None or r1 is None:
        return -1                       # errored game -> ignore
    return 0 if r0 > r1 else 1 if r1 > r0 else 2   # 0=seat0, 1=seat1, 2=tie


def play(agent_a, agent_b, n, max_steps=500):
    """Play n games of (seat0=agent_a, seat1=agent_b). Returns (wins_a, wins_b, ties)."""
    wa = wb = t = 0
    for _ in range(n):
        env = make("orbit_wars", debug=False,
                   configuration={"num_players": 2, "episodeSteps": max_steps})
        env.reset()
        try:
            w = _winner(env.run([agent_a, agent_b])[-1])
        except Exception as e:
            print(f"    game error: {type(e).__name__}", flush=True); continue
        if w == 0:
            wa += 1
        elif w == 1:
            wb += 1
        elif w == 2:
            t += 1
    return wa, wb, t


def _ffa_stats(final, seat):
    """Return (win, last) for the NN at `seat` in a finished FFA game.
    win = 1/k if the NN shares the top reward with k seats (1.0 = sole winner), else 0.
    last = 1.0 if the NN is the sole/tied minimum reward (the 4p turtle-death signal)."""
    rewards = [p.reward for p in final]
    if any(r is None for r in rewards):
        return None                       # errored game -> ignore
    my, top, bot = rewards[seat], max(rewards), min(rewards)
    k = sum(1 for r in rewards if r == top)
    win = 1.0 / k if my == top else 0.0
    last = 1.0 if (my == bot and my != top) else 0.0
    return win, last


def play_ffa(ck_agent, opps, seat, num_players=4, max_steps=500):
    """One FFA game: the NN at `seat`, the `opps` agents filling the other seats in order.
    Returns (win, last) per _ffa_stats, or None on an errored/crashed game."""
    agents = list(opps)
    agents.insert(seat, ck_agent)
    env = make("orbit_wars", debug=False,
               configuration={"num_players": num_players, "episodeSteps": max_steps})
    env.reset()
    try:
        return _ffa_stats(env.run(agents)[-1], seat)
    except Exception as e:
        print(f"    game error: {type(e).__name__}", flush=True)
        return None


def _run_ffa(args, panel):
    """4p FFA compass: each table = 3 distinct panel agents (sampled once, SAME tables for
    every checkpoint) + the NN, which rotates through all 4 seats. Rank by 1st-place share;
    last_rate exposes the 4p turtle-death failure that a 2p duel can't see. 4p random
    baseline = 0.25."""
    rng = np.random.default_rng(args.seed)
    npanel = len(panel)
    if npanel < 3:
        raise SystemExit(f"4p FFA needs >=3 panel agents, have {npanel}")
    tables = [sorted(rng.choice(npanel, size=3, replace=False).tolist())
              for _ in range(args.ffa_tables)]
    print(f"[ffa] {len(tables)} tables (NN + 3 panel, NN rotated over 4 seats):", flush=True)
    for t in tables:
        print(f"        {[panel[i][0] for i in t]}", flush=True)

    rows = []
    for spec in args.ckpts:
        path, _, label = spec.partition(":")
        t0 = time.time()
        try:
            obj = arena_submission.make_agent(path)
        except Exception as e:
            print(f"[{label}] LOAD FAILED ({type(e).__name__}: {e}) — skipping", flush=True)
            continue

        def ck_agent(obs, *_, _o=obj):
            return _o.act(obs) or []

        wins, lasts = [], []
        for tbl in tables:
            opps = [panel[i][1] for i in tbl]
            for seat in range(4):
                r = play_ffa(ck_agent, opps, seat)
                if r is None:
                    continue
                wins.append(r[0]); lasts.append(r[1])
        n = max(1, len(wins))
        win_rate, last_rate = float(np.mean(wins)), float(np.mean(lasts))
        rows.append((label, win_rate, last_rate, n))
        print(f"[{label}] ffa_win={win_rate:.3f} last_rate={last_rate:.3f} "
              f"(n={n}) in {time.time() - t0:.0f}s", flush=True)

    print("\n=== checkpoint robustness vs the Agents/ panel (4p FFA, real kaggle metric) ===")
    print(f"{'checkpoint':<12}{'ffa_win':>9}{'last_rate':>11}  (random win=0.25)")
    for label, win_rate, last_rate, _n in sorted(rows, key=lambda r: -r[1]):
        print(f"{label:<12}{win_rate:>9.3f}{last_rate:>11.3f}")
    print("\nVERDICT (4p): a faithful ladder compass ranks bcopp39 LAST (high last_rate = the "
          "turtle-death this duel-blind 2p eval missed) and a robust model on top. ffa_win < "
          "0.25 = worse than random seating; high last_rate = dies in a real field.")


def main():
    ap = argparse.ArgumentParser(description="rank checkpoints by robustness vs the Agents/ panel")
    ap.add_argument("--ckpts", nargs="+", default=[
        "prod_bc/checkpoints/arena_bc_folded_384.pt:clone",
        "prod_rl/checkpoints/pp_ppo_best_312_slim.pt:best_312",
        "prod_rl/checkpoints/pp_ppo_best_84_slim.pt:best_84",
        "prod_rl/checkpoints/pp_ppo_bcopponent39_slim.pt:bcopp39",
    ], help="path:label checkpoints to rank")
    ap.add_argument("--panel-root", default=os.path.join(ROOT, "Agents", "agents"))
    ap.add_argument("--per-family", type=int, default=1, help="panel agents per family dir")
    ap.add_argument("--games", type=int, default=1, help="games per SEAT per pairing (x2 seats)")
    ap.add_argument("--players", type=int, default=2, choices=(2, 4),
                    help="2 = head-to-head per opponent (default); 4 = FFA vs mixed panel tables")
    ap.add_argument("--ffa-tables", type=int, default=6,
                    help="(4p only) # of random 3-opponent table compositions; each played "
                         "with the NN rotated through all 4 seats")
    ap.add_argument("--seed", type=int, default=0, help="(4p only) RNG seed for table sampling")
    args = ap.parse_args()

    panel = discover_panel(args.panel_root, args.per_family)
    print(f"[panel] {len(panel)} opponents: {[n for n, _ in panel]}", flush=True)
    if not panel:
        raise SystemExit("no panel agents loaded")

    if args.players == 4:
        return _run_ffa(args, panel)

    rows = []
    for spec in args.ckpts:
        path, _, label = spec.partition(":")
        t0 = time.time()
        try:
            obj = arena_submission.make_agent(path)
        except Exception as e:
            print(f"[{label}] LOAD FAILED ({type(e).__name__}: {e}) — skipping", flush=True)
            continue
        # kaggle calls agents with (obs, configuration); a 2-param wrapper would bind
        # `configuration` over the checkpoint. Swallow the extra arg so `obj` is preserved.
        def ck_agent(obs, *_, _o=obj):
            return _o.act(obs) or []
        per = {}
        for pname, pag in panel:
            wa, wb, t = play(ck_agent, pag, args.games)          # checkpoint on seat 0
            wb2, wa2, t2 = play(pag, ck_agent, args.games)        # checkpoint on seat 1
            wins, losses, ties = wa + wa2, wb + wb2, t + t2
            n = max(1, wins + losses + ties)
            wr = (wins + 0.5 * ties) / n
            per[pname] = wr
            print(f"  {label:<10} vs {pname:<24} wr={wr:.2f}  ({wins}-{losses}-{ties})", flush=True)
        wrs = list(per.values())
        rows.append((label, float(np.mean(wrs)), float(np.min(wrs)),
                     min(per, key=per.get)))
        print(f"[{label}] mean_wr={np.mean(wrs):.3f} worst={np.min(wrs):.3f} "
              f"in {time.time() - t0:.0f}s", flush=True)

    print("\n=== checkpoint robustness vs the Agents/ panel (real kaggle metric) ===")
    print(f"{'checkpoint':<12}{'mean_wr':>9}{'worst_wr':>10}  worst_vs")
    for label, mean_wr, worst_wr, worst_vs in sorted(rows, key=lambda r: -r[1]):
        print(f"{label:<12}{mean_wr:>9.3f}{worst_wr:>10.3f}  {worst_vs}")
    print("\nVERDICT: if this ranks bcopp39 LAST and clone on top, win-vs-panel is a "
          "faithful compass + a real training field. If it inverts/ties, the panel is "
          "too correlated (forks of one top-1 agent) to be the field we need.")


if __name__ == "__main__":
    main()
