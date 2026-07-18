"""Per-game decisiveness weight in [WEIGHT_FLOOR, 1] -- the headline signal-
quality fix.

Key data insight: good games end early (someone is eliminated); drags run to the
cap with a thin final margin (the exploiter farms a small lead). So length is the
primary tell. A drag/exploit game (~cap steps, thin margin) -> weight ~ floor; a
decisive game (early elimination, incl. a rare 250-turn breakthrough) -> weight
~ 1. Length itself is NOT penalized -- outcome decisiveness is.

These weights down-weight drag/messy positions in Phi_win / BC training so the
credit core isn't over-fit to drag-favorable states.
"""
WEIGHT_FLOOR = 0.1


def _clip01(x):
    return max(0.0, min(1.0, x))


def game_decisiveness(rewards, final_shares, n_steps, cap=500):
    """rewards: per-seat final reward; final_shares: per-seat ship-share in [0,1]
    at the last step; n_steps: episode length; cap: episodeSteps.

    Cap-finish => scale by dominance (winner's final ship-share margin). Early
    finish (elimination) => fully decisive regardless of length."""
    if not final_shares:
        return WEIGHT_FLOOR

    if rewards:
        win_idx = max(range(len(rewards)), key=lambda i: rewards[i])
        winner_share = final_shares[win_idx] if win_idx < len(final_shares) else max(final_shares)
        others = [s for i, s in enumerate(final_shares) if i != win_idx]
    else:
        winner_share = max(final_shares)
        others = [s for s in final_shares if s is not winner_share]
    runner_up = max(others) if others else 0.0
    margin = winner_share - runner_up

    ended_early = n_steps < cap - 1
    d = 1.0 if ended_early else margin
    return WEIGHT_FLOOR + (1.0 - WEIGHT_FLOOR) * _clip01(d)


if __name__ == "__main__":
    import argparse

    from . import episodes

    ap = argparse.ArgumentParser(
        description="Per-game decisiveness weights + per-agent decisiveness")
    ap.add_argument("folder")
    args = ap.parse_args()

    metas = list(episodes.iter_game_meta(args.folder))
    print(f"{'episode':14} {'len':>5} {'early':>6} {'margin':>7} {'weight':>7}  agents")
    weights = []
    for m in metas:
        weights.append(m["weight"])
        names = (m.get("team_names") or [])
        print(f"{str(m['episode_id'])[:12]:14} {m['n_steps']:>5} "
              f"{str(m['ended_early']):>6} {m['margin']:>7.3f} {m['weight']:>7.3f}  "
              f"{names}")
    if weights:
        lo = sum(1 for w in weights if w <= WEIGHT_FLOOR + 0.05)
        print(f"\n{len(weights)} games  mean weight={sum(weights)/len(weights):.3f}  "
              f"low-weight (drag) cluster: {lo}")
