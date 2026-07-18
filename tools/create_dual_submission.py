#!/usr/bin/env python3
"""Package TWO trained checkpoints into ONE Kaggle submission that routes by player
count: a 2-player model for 1v1 games and a 4-player model for FFA.

Same package tree + runtime as ``create_bc_submission.py`` (torch + the arena
feature/model stack), but the bundle ships two weight files and a routing
``main.py``. Player count is inferred from the observation with the runtime's own
``arena_submission._num_players``; it is reset at step 0 and taken as a monotonic
max within a game (players only die, so the max over the game is the true count and
never flips a 4p game to the 2p model after an elimination).

    <out>.zip
      main.py                 # entry: routes agent(obs) -> 2p or 4p model
      bc_weights_2p.pt        # the 1v1 checkpoint (slim: model + arch only)
      bc_weights_4p.pt        # the FFA checkpoint
      prod_bc/... prod_rl/... rl/...   # identical tree to create_bc_submission

Usage:
    python tools/create_dual_submission.py --p2 CK2.pt --p4 CK4.pt -o submission_dual.zip
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from create_bc_submission import FILES   # reuse the bundled package file list

MAIN_PY = '''\
"""Dual-model Kaggle entry: routes agent(obs) by player count (2p vs 4p).

kaggle_environments exec()s this file with NO __file__, so the bundle dir is found
from cwd / sys.path / a glob (never __file__). Both models load at import; routing
per game uses the runtime's own _num_players, reset at step 0 and taken as the
monotonic max within the game (players only die -> max == the true starting count).
"""
import glob
import os
import sys

import torch
# Kaggle runs each competing agent in its OWN process; with default torch threading,
# 2-4 agents x N threads oversubscribe the constrained validation CPU -> the project's
# documented ~20x slowdown (user-machine-4-cores), which reads as a validation hang.
# Single-threaded inference is faster here and is what avoids the timeout.
torch.set_num_threads(1)


def _bundle_dir():
    cands = [os.getcwd()] + [p for p in sys.path if p]
    for d in cands:
        if os.path.isdir(os.path.join(d, "prod_bc")) and \\
           os.path.exists(os.path.join(d, "bc_weights_2p.pt")):
            return d
    for d in cands:
        if os.path.isdir(os.path.join(d, "prod_bc")):
            return d
    hits = glob.glob(os.path.join(os.getcwd(), "**", "bc_weights_2p.pt"), recursive=True)
    return os.path.dirname(hits[0]) if hits else os.getcwd()


_HERE = _bundle_dir()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from prod_bc.arena_submission import make_agent, _num_players, _getter

_WEIGHTS = {"2p": os.environ.get("BC_WEIGHTS_2P") or os.path.join(_HERE, "bc_weights_2p.pt"),
            "4p": os.environ.get("BC_WEIGHTS_4P") or os.path.join(_HERE, "bc_weights_4p.pt")}
_AGENTS = {}             # bucket -> agent, built LAZILY on first use
_GAME = {"players": 0}   # reset at step 0, monotonic-max within a game


def agent(obs):
    get = _getter(obs)
    if int(get("step", 0) or 0) == 0:
        _GAME["players"] = 0
    _GAME["players"] = max(_GAME["players"], _num_players(get))
    bucket = "4p" if _GAME["players"] >= 4 else "2p"
    a = _AGENTS.get(bucket)
    if a is None:
        # Load ONLY the model this game needs (a 2p game never pays for the 4p model):
        # same memory/init footprint as a single-model submission.
        a = _AGENTS[bucket] = make_agent(_WEIGHTS[bucket])
    return a.act(obs)
'''


def _stage(project_root: Path, ck2: Path, ck4: Path, stage: Path) -> None:
    for src_rel, dst_rel in FILES:
        src = project_root / src_rel
        if not src.exists():
            raise SystemExit(f"missing required source file: {src}")
        dst = stage / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copy2(ck2, stage / "bc_weights_2p.pt")
    shutil.copy2(ck4, stage / "bc_weights_4p.pt")
    (stage / "main.py").write_text(MAIN_PY, encoding="utf-8")


_VERIFY_CODE = '''
import os, time
os.chdir(r"{stage}")
# Reproduce the kaggle loader EXACTLY (exec agent file, no __file__, cwd=bundle) and
# run BOTH a 2-agent and a 4-agent FULL-LENGTH episode (default episodeSteps, no short
# cap) so each routing path + its decode is exercised end-to-end at BUILD time — and so
# a slow / non-terminating game surfaces here instead of as a competition timeout.
from kaggle_environments import make
for n in (2, 4):
    env = make("orbit_wars", debug=True)
    t0 = time.time()
    env.run(["main.py"] * n)
    dt = time.time() - t0
    steps = len(env.steps)
    statuses = [s["status"] for s in env.state]
    print(f"PLAYERS {{n}}: {{steps}} steps in {{dt:.1f}}s ({{dt/max(1,steps):.2f}}s/step) STATUSES {{statuses}}")
    bad = [s for s in statuses if s not in ("DONE", "ACTIVE", "INACTIVE")]
    if bad:
        raise SystemExit(f"{{n}}p run produced bad statuses: " + repr(statuses))
print("bundle-ok")
'''


def _verify_bundle(stage: Path) -> None:
    res = subprocess.run([sys.executable, "-c", _VERIFY_CODE.format(stage=str(stage))],
                         capture_output=True, text=True)
    if res.returncode != 0 or "bundle-ok" not in res.stdout:
        raise SystemExit("staged bundle failed validation run:\n"
                         + res.stdout[-4000:] + res.stderr[-4000:])


def _zip(stage: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(stage))


def _resolve(project_root: Path, p: str) -> Path:
    ck = Path(p)
    if not ck.is_absolute():
        ck = (project_root / ck) if not ck.exists() else ck
    if not ck.exists():
        raise SystemExit(f"checkpoint not found: {ck}")
    return ck


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--p2", required=True, help="2-player (1v1) checkpoint .pt")
    parser.add_argument("--p4", required=True, help="4-player (FFA) checkpoint .pt")
    parser.add_argument("-o", "--output", default="submission_dual.zip",
                        help="output zip path (default: submission_dual.zip)")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the staged-bundle 2p+4p episode check")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    ck2 = _resolve(project_root, args.p2)
    ck4 = _resolve(project_root, args.p4)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = project_root / out_path

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        _stage(project_root, ck2, ck4, stage)
        if not args.no_verify:
            _verify_bundle(stage)
        _zip(stage, out_path)

    size_mb = out_path.stat().st_size / 1e6
    print(f"Wrote {out_path} ({size_mb:.1f} MB)  [2p: {ck2.name} | 4p: {ck4.name}]")


if __name__ == "__main__":
    main()
