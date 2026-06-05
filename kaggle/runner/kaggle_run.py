#!/usr/bin/env python
"""Kaggle kernel entry: run the Orbit Wars league on Kaggle's 4-core / 30GB CPU box.

Code + artifacts come from the attached private dataset
(yigitkayali/orbitwars-rl-code), mounted read-only at INPUT with the repo layout
(rl/, static_league/, main_agent/, new_agent.py + the shaped checkpoint and the
pwin model). We add it to sys.path, point ORBITWARS_STATIC_DIR at the (space-free)
static_league copy, and call `train_league.main()` in-process so logs stream live
into the notebook. The output checkpoint goes to /kaggle/working (the only writable
dir, saved as the kernel's output).

Two update paths:
  - CODE change in rl/  -> re-stage + `kaggle datasets version` (kaggle/push.sh).
  - just the RUN args   -> edit ARGS below + `kaggle kernels push -p kaggle/runner`
                           (no dataset re-version needed; the push triggers a run).
"""
import os
import sys

INPUT = "/kaggle/input/orbitwars-rl-code"
OUT = "/kaggle/working"

# make `import rl` / `main_agent` / `new_agent` resolve, in this process AND in the
# spawn-pool workers (multiprocessing 'spawn' propagates sys.path + os.environ).
sys.path.insert(0, INPUT)
os.environ["PYTHONPATH"] = INPUT + os.pathsep + os.environ.get("PYTHONPATH", "")
# space-free Static League location (see rl/opponents._STATIC_DIR override)
os.environ["ORBITWARS_STATIC_DIR"] = f"{INPUT}/static_league"

# --- the run (edit me, then `kaggle kernels push -p kaggle/runner`) ----------
ARGS = [
    "--ckpt",   f"{INPUT}/rl/checkpoints/actor_critic_shaped.pt",
    "--pwin",   f"{INPUT}/rl/offline/cache/pwin_model.joblib",
    "--save",   f"{OUT}/league.pt",
    "--save-every", "10",
    "--workers", "4",
    "--iters", "100",
    "--games-per-iter", "16",
    "--horizon", "0",
    "--static-tiers", "600,800",
]
# ----------------------------------------------------------------------------

sys.argv = ["train_league", *ARGS]
from rl.train_league import main  # noqa: E402  (after sys.path setup)

main()
