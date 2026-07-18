"""Closed-loop eval: the per-planet BC plays real games vs prod_high / new_agent.

The real gate every prior BC failed: does it *play* coherently in the wild, or
drift/freeze (covariate shift)? Decode each turn: for every owned planet with
launch-prob > tau, pick the target (argmax over reachable) and amount fraction,
emit a LaunchToken; the archive env compiles tokens -> engine moves. We report
win-rate (paired seeds, both seats) and launches/turn (freeze check: ~0 = froze).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "archive"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from rl import config, contract                       # noqa: E402
from rl.contract import LaunchToken                   # noqa: E402
from rl.env import OrbitWarsEnv                        # noqa: E402
from rl import eval_heldout                            # noqa: E402
from prod_bc.bc_model import PerPlanetBC               # noqa: E402
from prod_bc.bc_extract import AMOUNT_FRACS            # noqa: E402

_IS_ME = contract.PLANET_IDX["is_me"]
_ETA = contract.EDGE_IDX["eta_norm"]

# my fraction bucket -> archive amount-bucket index (by name)
_FRAC_NAME = {0: "frac_25", 1: "frac_50", 2: "frac_75", 3: "all_but_reserve"}
_FRAC_TO_BUCKET = {i: (config.AMOUNT_BUCKETS.index(n) if n in config.AMOUNT_BUCKETS else 0)
                   for i, n in _FRAC_NAME.items()}


def _decode(model, po, tau):
    """PlayerObs -> StructuredAction (list[LaunchToken]) + launch count."""
    t = po.tensors
    f = lambda a: torch.as_tensor(np.asarray(a)).float()
    pm = torch.as_tensor(np.asarray(t.planet_mask))
    emb, ctx = model.encode(f(t.planets).unsqueeze(0), pm.unsqueeze(0),
                            f(t.fleets).unsqueeze(0),
                            torch.as_tensor(np.asarray(t.fleet_mask)).unsqueeze(0),
                            f(t.glob).unsqueeze(0))
    emb, ctx = emb[0], ctx[0]
    edges = f(t.edges)
    owned = (torch.as_tensor(t.planets[:, _IS_ME]) > 0.5) & pm
    ll = model.launch_logits(emb.unsqueeze(0))[0]
    tokens = []
    for r in owned.nonzero(as_tuple=True)[0].tolist():
        if float(ll[r]) <= tau:
            continue
        # reachable targets: edge eta computed (< 1.0 == within 50 turns) & != self
        reach = (edges[r, :, _ETA] < 0.999) & pm
        reach[r] = False
        if not bool(reach.any()):
            continue
        tl = model.target_logits(emb, ctx, edges, r)
        tl = torch.where(reach, tl, torch.full_like(tl, -1e9))
        tr = int(tl.argmax())
        amt = int(model.amount_logits(emb, ctx, edges, r, tr).argmax())
        tokens.append(LaunchToken(r, tr, _FRAC_TO_BUCKET[amt]))
    return tokens


def _play(env, seat, opp_fn, model, seed, tau):
    env.opponents = {1 - seat: opp_fn}
    obs = env.reset(seed=seed)
    done, info, launches, turns = False, {}, 0, 0
    while not done:
        act = _decode(model, obs[seat], tau)
        launches += len(act); turns += 1
        obs, _, done, info = env.step({seat: act})
    tr = info["terminal_reward"][seat]
    return (1.0 if tr > 0 else 0.5 if tr == 0 else 0.0), launches / max(1, turns)


def _opp_factory(opp_name):
    """Return a callable that builds a fresh raw-obs opponent agent fn."""
    if opp_name == "prod_high":
        from prod_rl.env import scripted_prodhigh_agent
        return scripted_prodhigh_agent
    if opp_name == "new_agent":
        # new_agent.py lives at repo root (archive's loader looks in archive/).
        import importlib.util
        from itertools import count
        ctr = count()

        def _fresh():
            name = f"_bc_new_agent_{next(ctr)}"
            spec = importlib.util.spec_from_file_location(
                name, os.path.join(ROOT, "new_agent.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return lambda obs: mod.agent(obs) or []
        return _fresh
    return eval_heldout._opponent_factory(opp_name)


def evaluate(model, opp_name, pairs, tau, seed0=900_000):
    make_opp = _opp_factory(opp_name)
    envs = {s: OrbitWarsEnv(num_agents=2, controlled=(s,), horizon=None) for s in (0, 1)}
    outs, lpt = [], []
    for i in range(pairs):
        for s in (0, 1):
            o, l = _play(envs[s], s, make_opp(), model, seed0 + i, tau)
            outs.append(o); lpt.append(l)
    return {"win_rate": float(np.mean(outs)), "launches_per_turn": float(np.mean(lpt)),
            "games": len(outs), "froze": float(np.mean([x == 0 for x in lpt]))}


def main():
    ap = argparse.ArgumentParser(description="Closed-loop BC eval")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "prod_bc", "checkpoints", "bc_250.pt"))
    ap.add_argument("--opponents", default="new_agent,prod_high")
    ap.add_argument("--pairs", type=int, default=15)
    ap.add_argument("--tau", type=float, default=-5.0,
                    help="launch logit threshold (calibrated: -5 => froze 0, win 0.20 vs prod_high; "
                         "the break-the-freeze escape until DAgger fixes the early-expansion gate)")
    args = ap.parse_args()

    blob = torch.load(args.ckpt, weights_only=False)
    model = PerPlanetBC()
    model.load_state_dict(blob["model_state"])
    model.eval()
    print(f"[eval] {args.ckpt} tau={args.tau} | imitation: {blob.get('metrics')}", flush=True)
    for opp in args.opponents.split(","):
        with torch.no_grad():
            r = evaluate(model, opp.strip(), args.pairs, args.tau)
        print(f"  vs {opp.strip():10} win_rate={r['win_rate']:.3f} "
              f"launches/turn={r['launches_per_turn']:.1f} froze_frac={r['froze']:.2f} "
              f"({r['games']} games)", flush=True)


if __name__ == "__main__":
    main()
