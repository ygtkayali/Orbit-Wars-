#!/usr/bin/env python3
"""Plot training metrics from rl/training_log.jsonl.

Usage:
    python tools/plot_training.py
    python tools/plot_training.py --window 50 --out training.png
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent.parent
LOG_PATH = ROOT / "rl" / "training_log.jsonl"


def _load(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _rolling(values, window):
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        valid = [v for v in chunk if not (isinstance(v, float) and math.isnan(v))]
        out.append(sum(valid) / len(valid) if valid else float("nan"))
    return out


def plot(records, window, out_path):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    eps        = [r["ep"]         for r in records]
    losses     = [r["loss"]       for r in records]
    advantages = [r["advantage"]  for r in records]
    returns    = [r["G"]          for r in records]
    baselines  = [r["baseline"]   for r in records]
    outcomes   = [r["outcome"]    for r in records]   # +1 / 0 / -1
    n_dec      = [r["n_decisions"] for r in records]

    win_binary = [1 if o > 0 else 0 for o in outcomes]
    roll_wr    = _rolling(win_binary, window)
    roll_loss  = _rolling(losses,     window)
    roll_adv   = _rolling(advantages, window)
    roll_G     = _rolling(returns,    window)
    roll_base  = _rolling(baselines,  window)
    roll_ndec  = _rolling(n_dec,      window)

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle("RL Training Metrics", fontsize=14, fontweight="bold")

    # ── panel 1: loss ──────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(eps, losses, alpha=0.15, color="tab:red", linewidth=0.8, label="raw")
    ax.plot(eps, roll_loss, color="tab:red", linewidth=1.5, label=f"smooth (w={window})")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_ylabel("REINFORCE Loss")
    ax.legend(loc="upper right", fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

    # ── panel 2: win rate ──────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(eps, roll_wr, color="tab:green", linewidth=1.5, label=f"win rate (w={window})")
    ax.axhline(0.5, color="gray", linewidth=0.5, linestyle="--", label="50%")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Win Rate")
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    ax.legend(loc="upper right", fontsize=8)

    # ── panel 3: return / baseline / advantage ─────────────────────────────────
    ax = axes[2]
    ax.plot(eps, roll_G,    color="tab:blue",   linewidth=1.5, label="G (return)")
    ax.plot(eps, roll_base, color="tab:orange", linewidth=1.5, label="baseline (EMA)")
    ax.plot(eps, roll_adv,  color="tab:purple", linewidth=1.2, linestyle="--", label="advantage")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Return / Advantage")
    ax.legend(loc="upper right", fontsize=8)

    # ── panel 4: decisions per episode ────────────────────────────────────────
    ax = axes[3]
    ax.plot(eps, n_dec,     alpha=0.2,  color="tab:gray", linewidth=0.8)
    ax.plot(eps, roll_ndec, color="tab:gray", linewidth=1.5, label=f"decisions/ep (w={window})")
    ax.set_ylabel("RL Decisions / Episode")
    ax.set_xlabel("Episode")
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {out_path}")
    else:
        plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log",    default=str(LOG_PATH), help="path to training_log.jsonl")
    p.add_argument("--window", type=int, default=30,  help="rolling average window")
    p.add_argument("--out",    default=None,           help="save to file instead of showing")
    args = p.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"No log found at {path}. Run train_rl.py first.")
        return

    records = _load(path)
    print(f"Loaded {len(records)} episodes  (ep {records[0]['ep']}–{records[-1]['ep']})")
    wins   = sum(1 for r in records if r["outcome"] >  0)
    losses = sum(1 for r in records if r["outcome"] <  0)
    draws  = sum(1 for r in records if r["outcome"] == 0)
    print(f"W/L/D = {wins}/{losses}/{draws}  win%={100*wins/len(records):.1f}%")

    plot(records, args.window, args.out)


if __name__ == "__main__":
    main()
