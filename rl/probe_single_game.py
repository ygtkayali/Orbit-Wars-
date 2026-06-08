"""Probe A -- single-game fidelity test (open-loop).

Two independent gates on the single auto-picked strongest 2p decisive human win:

  A0 (ceiling): `invert.hit_rate_report` on the winner's moves -> conflict-phase
    hit-rate. Gate >= 85% => the (source, target, amount) schema can express this
    top play. < 85% => top play uses moves the schema can't represent -> enrich
    the action space before training. Stop here.

  A1 (overfit): build a one-game BC dataset from the same winner's records and
    train the existing `BCPolicy` with NO regularization (AdamW weight_decay=0)
    to convergence, then teacher-force-evaluate on that same game. Recovery
    (per-head + launch-exact) approaching the A0 ceiling => architecture /
    encoding / loss / masking are sound. Can't fit one game => machinery bug,
    found cheaply.

This is the lean path: A0 -> A1 only. A2 (drift) and Probe B are out of scope.

Almost everything is reused: game selection from `episodes.game_meta`, the
inversion gate from `invert.hit_rate_report`, and the single-file dataset
builder + policy + train/eval from `train_bc`. `train_bc.evaluate` already
reports teacher-forced per-head accuracy (true source fed to the target head,
true source+target to the amount head) plus `launch_exact`, which is exactly the
A1 recovery metric.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch

from . import train_bc
from .offline import episodes, invert, phase


def _scan_game_metas(folders):
    """One load per replay: yield (path, meta) for every *.json in `folders`."""
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            yield path, episodes.game_meta(data)


def _winner_strength(metas):
    """name -> winrate * avg decisive-win weight (same shape as teacher score).

    Computed inline from the metas already scanned so game selection needs only a
    single pass over the replays."""
    games = defaultdict(int)
    wins = defaultdict(int)
    win_weight = defaultdict(float)
    for m in metas:
        names, rewards = m["team_names"], m["rewards"]
        if not rewards:
            continue
        top = max(rewards)
        unique = rewards.count(top) == 1
        for p, name in enumerate(names):
            if p >= len(rewards):
                continue
            games[name] += 1
            if unique and rewards[p] == top:
                wins[name] += 1
                win_weight[name] += m["weight"]
    return {
        n: (wins[n] / games[n]) * (win_weight[n] / wins[n]) if wins[n] else 0.0
        for n in games
    }


def _candidate_games(folders):
    """Rank 2-agent decisive wins by decisiveness x margin x winner strength.

    Returns a list of dicts (best first), each:
      {path, winner_seat, winner_name, weight, margin, score, meta}."""
    scanned = list(_scan_game_metas(folders))
    strength = _winner_strength(m for _p, m in scanned)
    cands = []
    for path, m in scanned:
        if m["n_agents"] != 2 or m["winner"] is None or m["margin"] <= 0:
            continue
        names = m["team_names"]
        seat = m["winner"]
        name = names[seat] if seat < len(names) else None
        if not name:
            continue
        score = m["weight"] * m["margin"] * (0.5 + strength.get(name, 0.0))
        cands.append({
            "path": path, "winner_seat": seat, "winner_name": name,
            "weight": m["weight"], "margin": m["margin"], "score": score,
            "meta": m,
        })
    cands.sort(key=lambda c: c["score"], reverse=True)
    return cands


def target_hhi(confirmed):
    """Herfindahl concentration of a turn's launches over target planets, by ship
    mass: sum_t (ships_to_t / total_ships)^2. 1.0 == all ships to one target (max
    focus); ~1/k for an even spread over k targets. `confirmed` is a list of the
    masker's launch tuples (src_id, tgt_id, send, ...). Returns None for a turn
    with no launches (concentration undefined)."""
    by_tgt = {}
    total = 0.0
    for launch in confirmed:
        tgt_id, send = launch[1], float(launch[2])
        by_tgt[tgt_id] = by_tgt.get(tgt_id, 0.0) + send
        total += send
    if total <= 0:
        return None
    return float(sum((s / total) ** 2 for s in by_tgt.values()))


def _conflict_ceiling(report):
    """Conflict-phase hit-rate from a `hit_rate_report` dict -> (rate, m, t)."""
    by_phase = report["by_phase"]
    cm = sum(by_phase.get(ph, {}).get("matched", 0) for ph in phase.CONFLICT_PHASES)
    ct = sum(by_phase.get(ph, {}).get("total", 0) for ph in phase.CONFLICT_PHASES)
    return (cm / ct if ct else float("nan")), cm, ct


def run_a0(path, winner_name):
    """A0 ceiling: invert the winner's logged moves on this game; print the
    full hit-rate report and return (report, conflict_ceiling)."""
    recs = list(episodes.iter_file_records(
        path, agent_filter=winner_name, actions_only=True))
    print(f"\n[A0] inverting {len(recs)} action-turns for winner={winner_name!r}")
    report = invert.hit_rate_report(recs, verbose=True)
    ceiling, _cm, _ct = _conflict_ceiling(report)
    return report, ceiling


def run_a1(path, winner_name, *, hidden, lr, epochs, batch_size, eval_every,
           seed, device, source_edges=True, target_inbound=False):
    """A1 overfit: build a one-game dataset for `winner_name`, train BCPolicy
    with no weight decay to convergence, teacher-force-evaluate on the same
    examples. Returns (model, final_metrics, build_stats)."""
    examples, stats = train_bc._file_to_examples(
        path, agent_filter={winner_name}, winning_only=False,
        hold_ratio=1.0, seed=seed, strict_amount=False)
    if not examples:
        raise SystemExit(
            "[A1] no BC examples built for this game -- every turn was dropped "
            "(check winner/inversion); cannot overfit.")

    print(f"\n[A1] single-game overfit dataset")
    print(f"  examples={len(examples)} launches={stats.launches} "
          f"holds={stats.holds}")
    print(f"  dropped: bad={stats.skipped_bad_action} "
          f"unmapped_target={stats.skipped_unmapped_target} "
          f"unbucketed_amount={stats.skipped_unbucketed_amount} "
          f"unconfirmed={stats.skipped_unconfirmed} "
          f"approx_amount={stats.approximated_amount}")
    print(f"  model=BCPolicy(hidden={hidden}, source_edges={source_edges}, "
          f"target_inbound={target_inbound}) "
          f"weight_decay=0 lr={lr} epochs={epochs} device={device} "
          f"params={train_bc._param_count(train_bc.BCPolicy(hidden=hidden, source_edges=source_edges, target_inbound=target_inbound)):,}")

    model = train_bc.BCPolicy(
        hidden=hidden, source_edges=source_edges,
        target_inbound=target_inbound).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    best = {"epoch": 0, "launch_exact": -1.0, "target_acc": 0.0}
    metrics = None
    for epoch in range(1, epochs + 1):
        loss = train_bc.train_epoch(
            model, examples, opt, device, batch_size, seed + epoch)
        if epoch % eval_every == 0 or epoch == epochs:
            metrics = train_bc.evaluate(model, examples, device, batch_size)
            print(f"\nepoch {epoch} loss/decision={loss:.4f}")
            train_bc._print_metrics("overfit", metrics)
            if metrics["launch_exact"] >= best["launch_exact"]:
                best = {
                    "epoch": epoch,
                    "launch_exact": metrics["launch_exact"],
                    "target_acc": metrics["target_acc"],
                }
    print(f"\n[A1] best overfit recovery @epoch {best['epoch']}: "
          f"launch_exact={best['launch_exact']:.1%} "
          f"target_acc={best['target_acc']:.1%}")
    return model, metrics, stats


def _verdict(ceiling, a1_metrics):
    """Print the spec's A0/A1 decision-tree verdict.

    A0 is itself a target-inversion hit-rate, so the apples-to-apples A1
    machinery check is overfit *target* recovery vs that ceiling. `launch_exact`
    is additionally capped by amount bucketing (see the A0 amount-coverage line)
    and by the source head, so it is reported as a diagnostic, not the gate. The
    lowest head is named as the component to chase -- if it has not plateaued,
    that is a training-length signal, not a confirmed limitation."""
    print("\n=== Probe A verdict ===")
    a0_ok = not np.isnan(ceiling) and ceiling >= 0.85
    print(f"A0 ceiling (conflict-phase target-inversion hit-rate): {ceiling:.1%} "
          f"-> {'OK (>=85%): the (source,target,amount) schema can express this play' if a0_ok else 'LOW (<85%): enrich the action space before training'}")
    if a1_metrics is None:
        print("A1: not run.")
        return
    src = a1_metrics["source_acc"]
    tgt = a1_metrics["target_acc"]
    amt = a1_metrics["amount_acc"]
    exact = a1_metrics["launch_exact"]
    heads = {"source": src, "target": tgt, "amount": amt}
    binding = min(heads, key=heads.get)
    target_sound = not np.isnan(ceiling) and tgt >= ceiling - 0.10
    print(f"A1 overfit recovery: src={src:.1%} tgt={tgt:.1%} amt={amt:.1%} "
          f"launch_exact={exact:.1%} (amount-bucket + source capped)")
    print(f"  target vs A0 ceiling: {tgt:.1%} vs {ceiling:.1%} -> "
          f"{'target machinery/encoding/loss/masking SOUND (approaches ceiling)' if target_sound else 'target recovery well below ceiling -> localize the machinery issue'}")
    print(f"  binding head: {binding} ({heads[binding]:.1%}) -- the component to "
          f"chase; if it has not plateaued, train longer before calling it a limitation")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="*",
                    help="episode replay folder(s)/glob(s); "
                         "default: orbit-wars-episodes-*")
    ap.add_argument("--episodes", dest="episodes_folder",
                    help="folder or glob of *.json episode replays")
    ap.add_argument("--path", help="pin a specific replay file (skip auto-pick)")
    ap.add_argument("--winner", help="winner TeamName for --path (required with --path)")
    ap.add_argument("--list", type=int, default=0, metavar="N",
                    help="print the top-N candidate games and exit")
    ap.add_argument("--force-a1", action="store_true",
                    help="run A1 even if the A0 ceiling gate fails")
    ap.add_argument("--skip-a1", action="store_true", help="run A0 only")
    ap.add_argument("--plain-source", action="store_true",
                    help="A1: disable the edge-augmented source head (default on)")
    ap.add_argument("--target-inbound", action="store_true",
                    help="A1: feed per-target committed-inbound into the target "
                         "head (WS1 decoder fix; default off)")
    # A1 training knobs (overfit: no regularization, train to convergence)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.episodes_folder:
        if args.folder:
            ap.error("provide either positional folder or --episodes, not both")
        args.folder = [args.episodes_folder]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = ("cuda" if args.device == "auto" and torch.cuda.is_available()
              else args.device)
    if device == "auto":
        device = "cpu"

    folders = train_bc._resolve_episode_folders(args.folder)

    # --- select the game -------------------------------------------------
    if args.path:
        if not args.winner:
            ap.error("--path requires --winner <TeamName>")
        path, winner_name = args.path, args.winner
        print(f"[pick] pinned path={path} winner={winner_name!r}")
    else:
        print(f"[pick] scanning {folders} for strongest 2p decisive win ...",
              flush=True)
        cands = _candidate_games(folders)
        if not cands:
            raise SystemExit("no 2-agent decisive win found in the given folders")
        if args.list:
            print(f"\ntop {min(args.list, len(cands))} candidate games:")
            print(f"{'score':>7} {'weight':>7} {'margin':>7}  winner  <- path")
            for c in cands[:args.list]:
                print(f"{c['score']:>7.3f} {c['weight']:>7.3f} {c['margin']:>7.3f}  "
                      f"{c['winner_name']:20} <- {os.path.basename(c['path'])}")
            return
        top = cands[0]
        path, winner_name = top["path"], top["winner_name"]
        m = top["meta"]
        print(f"[pick] {os.path.basename(path)}  winner_seat={top['winner_seat']} "
              f"winner={winner_name!r}")
        print(f"[pick] n_steps={m['n_steps']} margin={m['margin']:.3f} "
              f"weight={m['weight']:.3f} score={top['score']:.3f} "
              f"shares={[round(s, 3) for s in m['final_shares']]}")

    # --- A0 --------------------------------------------------------------
    _report, ceiling = run_a0(path, winner_name)

    # --- A1 --------------------------------------------------------------
    a1_metrics = None
    a0_failed = np.isnan(ceiling) or ceiling < 0.85
    if args.skip_a1:
        print("\n[A1] skipped (--skip-a1)")
    elif a0_failed and not args.force_a1:
        print(f"\n[A1] skipped: A0 ceiling {ceiling:.1%} < 85% -> per spec, stop "
              f"and enrich the action space before training (use --force-a1 to override)")
    else:
        _model, a1_metrics, _stats = run_a1(
            path, winner_name, hidden=args.hidden, lr=args.lr,
            epochs=args.epochs, batch_size=args.batch_size,
            eval_every=args.eval_every, seed=args.seed, device=device,
            source_edges=not args.plain_source,
            target_inbound=args.target_inbound)

    _verdict(ceiling, a1_metrics)


if __name__ == "__main__":
    main()
