#!/usr/bin/env python3
"""Package a trained arena BC checkpoint into a Kaggle submission zip.

Unlike ``create_submission.py`` (single-file bundle of the pure-numpy main_agent),
the BC agent needs torch + the arena feature/model stack, so this ships the real
package tree inside a zip alongside the weights:

    <out>.zip
      main.py                      # entry: defines agent(obs)
      bc_weights.pt                # the checkpoint
      prod_bc/{__init__,arena_features,arena_bc_model,arena_submission}.py
      prod_rl/{__init__,constants}.py
      prod_rl/arena/{__init__,movement_view,rewards_batched}.py
      rl/{__init__,constants,state,geometry,_geomkernel}.py

The agent featurizes directly from each observation (see arena_submission) — no
seed, no opponent moves, no kaggle-engine replay. The native geom kernel C source
is intentionally NOT shipped, so rl.geometry fails closed to pure Python.

Usage:
    python tools/create_bc_submission.py CHECKPOINT.pt [-o submission_bc.zip]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# (source path relative to repo root, destination path inside the bundle)
FILES = [
    ("prod_bc/__init__.py", "prod_bc/__init__.py"),
    ("prod_bc/arena_features.py", "prod_bc/arena_features.py"),
    ("prod_bc/arena_bc_model.py", "prod_bc/arena_bc_model.py"),
    ("prod_bc/arena_submission.py", "prod_bc/arena_submission.py"),
    ("prod_rl/__init__.py", "prod_rl/__init__.py"),
    ("prod_rl/constants.py", "prod_rl/constants.py"),
    ("prod_rl/arena/__init__.py", "prod_rl/arena/__init__.py"),
    ("prod_rl/arena/movement_view.py", "prod_rl/arena/movement_view.py"),
    ("prod_rl/arena/rewards_batched.py", "prod_rl/arena/rewards_batched.py"),
    ("rl/__init__.py", "rl/__init__.py"),
    ("rl/config.py", "rl/config.py"),
    ("rl/constants.py", "rl/constants.py"),
    ("rl/state.py", "rl/state.py"),
    ("rl/geometry.py", "rl/geometry.py"),
    ("rl/_geomkernel.py", "rl/_geomkernel.py"),
]

MAIN_PY = '''\
"""Kaggle submission entry for the arena per-planet BC. Defines agent(obs).

IMPORTANT: kaggle_environments runs this file via exec() with NO __file__ in the
namespace, so the bundle directory must be located from cwd / sys.path / a glob —
never from __file__ (that NameError is a "validation episode failed").
"""
import glob
import os
import sys


def _bundle_dir():
    """Directory that holds our `prod_bc` package + bc_weights.pt, found without
    __file__: cwd first, then sys.path entries, then a recursive search."""
    cands = [os.getcwd()] + [p for p in sys.path if p]
    for d in cands:
        if os.path.isdir(os.path.join(d, "prod_bc")) and \\
           os.path.exists(os.path.join(d, "bc_weights.pt")):
            return d
    for d in cands:
        if os.path.isdir(os.path.join(d, "prod_bc")):
            return d
    hits = glob.glob(os.path.join(os.getcwd(), "**", "bc_weights.pt"), recursive=True)
    return os.path.dirname(hits[0]) if hits else os.getcwd()


_HERE = _bundle_dir()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from prod_bc.arena_submission import make_agent

_weights = os.environ.get("BC_WEIGHTS") or os.path.join(_HERE, "bc_weights.pt")
_agent = make_agent(_weights)


def agent(obs):
    return _agent.act(obs)
'''


def _stage(project_root: Path, ckpt: Path, stage: Path) -> None:
    for src_rel, dst_rel in FILES:
        src = project_root / src_rel
        if not src.exists():
            raise SystemExit(f"missing required source file: {src}")
        dst = stage / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copy2(ckpt, stage / "bc_weights.pt")
    (stage / "main.py").write_text(MAIN_PY, encoding="utf-8")


_VERIFY_CODE = '''
import os, sys
os.chdir(r"{stage}")
# Reproduce the kaggle agent loader EXACTLY: it exec()s the agent file with NO
# __file__ in the namespace and cwd at the bundle dir. A short real episode then
# exercises import, weight-load, and decode the same way validation does.
from kaggle_environments import make
try:
    env = make("orbit_wars", configuration={{"episodeSteps": 30}}, debug=True)
except Exception:
    env = make("orbit_wars", debug=True)
env.run(["main.py", "main.py"])
statuses = [s["status"] for s in env.state]
print("STATUSES", statuses)
bad = [s for s in statuses if s not in ("DONE", "ACTIVE", "INACTIVE")]
if bad:
    raise SystemExit("agent run produced bad statuses: " + repr(statuses))
print("bundle-ok")
'''


def _verify_bundle(stage: Path) -> None:
    """Run a short real episode in a clean subprocess from the bundle dir, the
    way kaggle validates (exec the agent file with no __file__, cwd=bundle). This
    catches a missing dep, a checkpoint/arch mismatch, the __file__ NameError, and
    any decode-time crash at BUILD time instead of as a competition failure."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="trained arena BC .pt checkpoint")
    parser.add_argument("-o", "--output", default="submission_bc.zip",
                        help="output zip path (default: submission_bc.zip)")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip the staged-bundle import check")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = (project_root / ckpt) if not ckpt.exists() else ckpt
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = project_root / out_path

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        _stage(project_root, ckpt, stage)
        if not args.no_verify:
            _verify_bundle(stage)
        _zip(stage, out_path)

    size_mb = out_path.stat().st_size / 1e6
    print(f"Wrote {out_path} ({size_mb:.1f} MB)  [weights: {ckpt.name}]")


if __name__ == "__main__":
    main()
