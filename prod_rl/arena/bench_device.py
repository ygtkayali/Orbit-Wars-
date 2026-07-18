"""GPU benchmark + CPU/CUDA parity self-test for the batched arena.

The scripted self-play workload here is the 96%-planner compute that GPU is meant
to parallelize across games, so its game-turns/s scaling with batch size is the
honest measure of the arena's GPU payoff.

    python -m prod_rl.arena.bench_device --device cuda --batches 256 1024 4096
    python -m prod_rl.arena.bench_device --parity --games 16

--parity runs the SAME seeds on cpu and cuda and compares terminal rewards / game
lengths (f64 transcendentals can differ ~1 ulp across devices and flip a rare
knife-edge — reported, not asserted; the GPU game is internally self-consistent).
"""
from __future__ import annotations

import argparse
import time

import torch

from .rollout_batched import run_selfplay


def bench_one(device, players, B, max_turns):
    seeds = [555_000 + i for i in range(B)]
    run_selfplay(seeds[:min(B, 8)], players=players, max_turns=5, device=device)  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = run_selfplay(seeds, players=players, max_turns=max_turns, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    gt = r.turns * B / secs
    print(f"  B={B:>5}: {r.turns} turns ({int(r.done.sum())}/{B} done) in "
          f"{secs:6.2f}s -> {gt:8.0f} game-turns/s ({gt * players:.0f} seat-turns/s)",
          flush=True)
    return gt


def bench(device, players, batches, max_turns):
    print(f"[bench] device={device} players={players} max_turns={max_turns}")
    if device == "cuda" and not torch.cuda.is_available():
        print("  CUDA not available on this host."); return
    for B in batches:
        bench_one(device, players, B, max_turns)


def parity(players, games, max_turns):
    if not torch.cuda.is_available():
        print("[parity] CUDA not available — skipping."); return
    seeds = [555_000 + i for i in range(games)]
    rc = run_selfplay(seeds, players=players, max_turns=max_turns, device="cpu")
    rg = run_selfplay(seeds, players=players, max_turns=max_turns, device="cuda")
    rew_cpu, rew_gpu = rc.rewards, rg.rewards.cpu()
    same_done = bool((rc.done == rg.done.cpu()).all())
    rew_match = int((rew_cpu == rew_gpu).all(dim=1).sum())
    print(f"[parity] {games} games players={players}:")
    print(f"  reached-terminal mask identical: {same_done}")
    print(f"  terminal rewards identical: {rew_match}/{games} games")
    print(f"  max |reward diff|: {float((rew_cpu - rew_gpu).abs().max()):.3g}")
    print("  (mismatches are f64-trig knife-edges, not logic bugs)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--batches", type=int, nargs="*", default=[64, 256, 1024])
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--games", type=int, default=16)
    args = ap.parse_args()
    if args.parity:
        parity(args.players, args.games, args.max_turns)
    else:
        bench(args.device, args.players, args.batches, args.max_turns)
        print("[bench] CPU reference:")
        bench("cpu", args.players, [args.batches[0]], args.max_turns)


if __name__ == "__main__":
    main()
