"""Step-3: shaped-critic warm start on the BC policy's self-play distribution.

The PPO critic must value states the BC policy actually visits (the residual
`critic_shaped.pt` was fit on production_high-rerank states the per-planet policy
never sees). We collect BC self-play games run to the REAL terminal (engine caps
at 500 steps, winner-take-all) and fit `ShapedCritic` to the PBRS shaped value.

The shaped MC return of a terminal trajectory telescopes EXACTLY to the validated
level target (collect_value.py): with r_t = γΦ(s_{t+1}) − Φ(s_t) and a terminal
anchor r = term_r − Φ, ``Σ_{k≥t} γ^{k-t} r_k = γ^{T-1-t}·term_r − Φ(s_t)``. So we
reuse `collect_pp_selfplay` and Monte-Carlo its shaped rewards — no separate Φ
bookkeeping — then hand the (features, return) rows to the archived, gate-proven
critic trainer unchanged.

Gate: held-out EV ≥ 0.6 with roughly flat residual bins (the Phase-2 bar).

Run:  python -m prod_rl.pp_critic_warmstart --ckpt prod_bc/checkpoints/arena_bc_final_boss.pt \
          --games 256 --players 2 --out prod_rl/checkpoints/pp_critic.pt
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from prod_rl.constants import GAMMA
from prod_bc.arena_bc_model import ArenaPerPlanetBC
from prod_rl.pp_rollout import collect_pp_selfplay
from prod_rl.archive.residual.train_critic import train


def _mc_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    G = np.zeros_like(rewards, dtype=np.float32)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = float(rewards[t]) + gamma * acc
        G[t] = acc
    return G


def _subsample(length: int, max_steps: int | None) -> np.ndarray:
    if not max_steps or length <= max_steps:
        return np.arange(length)
    return np.unique(np.linspace(0, length - 1, max_steps).round().astype(int))


def _episode_to_rows(ep, max_steps):
    """PPEpisode (terminal) -> (arrays, shaped_returns) in train_critic format."""
    rets_full = _mc_returns(ep.rewards, GAMMA)
    keep = _subsample(len(ep.critic_rows), max_steps)
    rows = [ep.critic_rows[i] for i in keep]
    rets = rets_full[keep]
    max_P = max(r["planets"].shape[0] for r in rows)
    n = len(rows); Fc = rows[0]["planets"].shape[1]
    planets = np.zeros((n, max_P, Fc), dtype=np.float32)
    mask = np.zeros((n, max_P), dtype=bool)
    for j, r in enumerate(rows):
        P = r["planets"].shape[0]
        planets[j, :P] = r["planets"]; mask[j, :P] = r["planet_mask"]
    arrays = {"planets": planets, "planet_mask": mask,
              "glob": np.stack([r["glob"] for r in rows])}
    return arrays, rets


def collect(model, *, games, players, temperature, chunk, max_steps, seed0,
            generator, device, separated=False):
    """Chunked batched self-play -> games list (paired seats grouped by seed)."""
    out_games = []
    n_trunc = 0
    done = 0
    t0 = time.time()
    while done < games:
        b = min(chunk, games - done)
        seeds = [seed0 + done + i for i in range(b)]
        eps = collect_pp_selfplay(model, seeds, players=players,
                                  temperature=temperature, max_turns=505,
                                  generator=generator, device=device, record=False,
                                  separated=separated)
        by_seed: dict[int, list] = {}
        for ep in eps:
            if not ep.terminal:
                n_trunc += 1
                continue
            by_seed.setdefault(ep.seed, []).append(_episode_to_rows(ep, max_steps))
        out_games.extend(by_seed.values())
        done += b
        rate = done / max(1e-6, time.time() - t0)
        print(f"[pp-critic] collected {done}/{games} games "
              f"({rate:.1f} g/s, {n_trunc} truncated dropped)", flush=True)
    return out_games


def main():
    ap = argparse.ArgumentParser(description="per-planet shaped-critic warm start")
    ap.add_argument("--ckpt", default="prod_bc/checkpoints/arena_bc_final_boss.pt")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--players", type=int, default=2, choices=(2, 4))
    ap.add_argument("--mix-4p-ratio", type=float, default=0.0,
                    help="if >0, collect this fraction of games at 4p and the rest at "
                         "2p and fit ONE critic on the combined data (the mixed-A "
                         "critic). The critic input carries the player-count signal "
                         "(phi_lane shifts -0.5 in 4p, planet-fraction globs shift), so "
                         "one value fn can serve both. 0 = single --players (default).")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="match the PPO collection temperature (state distribution)")
    ap.add_argument("--chunk", type=int, default=32, help="games per batched rollout")
    ap.add_argument("--max-steps", type=int, default=80, help="rows kept per seat")
    ap.add_argument("--seed0", type=int, default=1_000)
    ap.add_argument("--data", default="prod_rl/data/pp_selfplay.pt")
    ap.add_argument("--out", default="prod_rl/checkpoints/pp_critic.pt")
    # critic-trainer pass-through
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    ck = torch.load(args.ckpt, weights_only=False, map_location=device)
    model = ArenaPerPlanetBC(ck["hidden"], arch=ck["arch"], n_layers=ck["n_layers"],
                             n_heads=ck["n_heads"], hm=ck["hm"]).to(device).eval()
    model.load_state_dict(ck["model"])
    separated = bool(ck.get("separated", False))   # match the policy's decode for the value distribution
    gen = torch.Generator(device=device).manual_seed(args.seed)
    print(f"[pp-critic] device={device} games={args.games} players={args.players} "
          f"temp={args.temperature} separated={separated}", flush=True)

    if args.mix_4p_ratio > 0.0:
        n4 = int(round(args.games * args.mix_4p_ratio))
        n2 = args.games - n4
        print(f"[pp-critic] MIXED-A critic: {n2} games @2p + {n4} games @4p", flush=True)
        g2 = (collect(model, games=n2, players=2, temperature=args.temperature,
                      chunk=args.chunk, max_steps=args.max_steps, seed0=args.seed0,
                      generator=gen, device=device, separated=separated) if n2 else [])
        # distinct seed0 so the 4p maps don't collide with the 2p batch
        g4 = (collect(model, games=n4, players=4, temperature=args.temperature,
                      chunk=args.chunk, max_steps=args.max_steps, seed0=args.seed0 + 500_000,
                      generator=gen, device=device, separated=separated) if n4 else [])
        games = g2 + g4
        players_tag = f"mixed_2p{n2}_4p{n4}"
    else:
        games = collect(model, games=args.games, players=args.players,
                        temperature=args.temperature, chunk=args.chunk,
                        max_steps=args.max_steps, seed0=args.seed0, generator=gen,
                        device=device, separated=separated)
        players_tag = args.players
    os.makedirs(os.path.dirname(args.data) or ".", exist_ok=True)
    n_rows = sum(r.shape[0] for g in games for _, r in g)
    torch.save({"games": games, "gamma": GAMMA, "players": players_tag}, args.data)
    print(f"[pp-critic] saved {len(games)} games / {n_rows} rows -> {args.data}", flush=True)

    train(args.data, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
          weight_decay=args.wd, test_frac=args.test_frac, seed=args.seed,
          device=("cuda" if device == "cuda" else "cpu"))


if __name__ == "__main__":
    main()
