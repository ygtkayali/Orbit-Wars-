"""Per-agent decisive-win quality -> BC teacher selection.

A high raw win-rate can come from a *dragger/exploiter* that farms a thin lead to
the cap -- exactly the games we down-weight (see `decisiveness`). So the teacher
is ranked by decisive-win quality, not raw win-rate:

    score = win_rate * avg_decisiveness_of_wins

with a `min_games` floor and an `exclude` list for known exploiters (pass the
name(s); empty by default -- at small scale no dragger is yet visible).

Phi_win still trains on ALL games (value-under-strong-play wants the data); only
BC filters to the chosen teacher's seats.
"""
from collections import defaultdict

from . import episodes


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def agent_stats(folder):
    """name -> {games, wins, draws, winrate, avg_win_margin, elim_win_frac,
    avg_decisiveness_of_wins}."""
    stats = defaultdict(lambda: {
        "games": 0, "wins": 0, "draws": 0,
        "win_margins": [], "win_weights": [], "elim_wins": 0,
    })
    for m in episodes.iter_game_meta(folder):
        names, rewards = m["team_names"], m["rewards"]
        if not rewards:
            continue
        top = max(rewards)
        n_top = rewards.count(top)
        for p, name in enumerate(names):
            if p >= len(rewards):
                continue
            s = stats[name]
            s["games"] += 1
            if rewards[p] == top:
                if n_top > 1:
                    s["draws"] += 1
                else:
                    s["wins"] += 1
                    s["win_margins"].append(m["margin"])
                    s["win_weights"].append(m["weight"])
                    if m["ended_early"]:
                        s["elim_wins"] += 1
    out = {}
    for name, s in stats.items():
        g, w = s["games"], s["wins"]
        out[name] = {
            "games": g, "wins": w, "draws": s["draws"],
            "winrate": w / g if g else 0.0,
            "avg_win_margin": _mean(s["win_margins"]),
            "elim_win_frac": s["elim_wins"] / w if w else 0.0,
            "avg_decisiveness_of_wins": _mean(s["win_weights"]),
        }
    return out


def best_teacher(folder, min_games=1, exclude=()):
    """Strongest agent by decisive-win score (winrate x avg win decisiveness),
    requiring >= min_games and not in `exclude`."""
    exclude = set(exclude or ())
    st = agent_stats(folder)
    cand = [(n, s) for n, s in st.items()
            if s["games"] >= min_games and n not in exclude]
    if not cand:
        return None
    return max(cand, key=lambda kv: (
        kv[1]["winrate"] * kv[1]["avg_decisiveness_of_wins"], kv[1]["games"],
    ))[0]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Per-agent decisive-win quality")
    ap.add_argument("folder")
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    st = agent_stats(args.folder)
    print(f"{'agent':24} {'W/G':>7} {'winrate':>8} {'margin':>7} "
          f"{'elim%':>6} {'decisv':>7} {'score':>7}")
    for name, s in sorted(st.items(),
                          key=lambda kv: -kv[1]["winrate"] * kv[1]["avg_decisiveness_of_wins"]):
        score = s["winrate"] * s["avg_decisiveness_of_wins"]
        print(f"{str(name):24} {s['wins']:>3}/{s['games']:<3} {s['winrate']:>8.1%} "
              f"{s['avg_win_margin']:>7.3f} {s['elim_win_frac']:>6.0%} "
              f"{s['avg_decisiveness_of_wins']:>7.3f} {score:>7.3f}")
    print(f"\nbest teacher (min_games=2, exclude={args.exclude}): "
          f"{best_teacher(args.folder, min_games=2, exclude=args.exclude)}")
