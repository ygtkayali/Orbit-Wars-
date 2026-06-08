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
import tarfile
from pathlib import Path

INPUT_DATASET = Path("/kaggle/input/orbitwars-rl-code")
EXTRACTED = Path("/kaggle/working/orbitwars-rl-code")
OUT = "/kaggle/working"


def _find_or_unpack_input():
    """Return a writable/readable code root containing rl/.

    Kaggle datasets uploaded with `--dir-mode tar` may mount directories as
    rl.tar/main_agent.tar/static_league.tar instead of expanded folders. Unpack
    those into /kaggle/working, then import from there.
    """
    if (EXTRACTED / "rl").is_dir():
        return EXTRACTED

    roots = []
    if INPUT_DATASET.exists():
        roots.append(INPUT_DATASET)
    input_root = Path("/kaggle/input")
    roots.extend(p for p in input_root.rglob("*") if p.is_dir())
    roots = sorted(dict.fromkeys(roots))
    for root in roots:
        if (root / "rl").is_dir():
            return root

    EXTRACTED.mkdir(parents=True, exist_ok=True)
    archives = []
    for root in roots:
        archives.extend(sorted(root.rglob("*.tar")))
    archives = sorted(dict.fromkeys(archives))
    if archives:
        for archive in archives:
            with tarfile.open(archive) as tf:
                names = tf.getnames()
                top = archive.stem
                has_top_dir = any(name.split("/", 1)[0] == top for name in names)
                target = EXTRACTED
                if top in {"rl", "main_agent", "static_league"} and not has_top_dir:
                    target = EXTRACTED / top
                    target.mkdir(parents=True, exist_ok=True)
                print(f"[kaggle-runner] extracting {archive} -> {target}", flush=True)
                tf.extractall(target)
        if (EXTRACTED / "rl").is_dir():
            return EXTRACTED

    listing = []
    for root in [input_root, *roots[:40]]:
        if root.exists():
            listing.append(f"{root}:")
            listing.extend(f"  {p.name}" for p in sorted(root.iterdir())[:30])
    raise RuntimeError("Could not find staged rl/ package. Kaggle input listing:\n"
                       + "\n".join(listing))


INPUT = str(_find_or_unpack_input())

# make `import rl` / `main_agent` / `new_agent` resolve, in this process AND in the
# spawn-pool workers (multiprocessing 'spawn' propagates sys.path + os.environ).
sys.path.insert(0, INPUT)
os.environ["PYTHONPATH"] = INPUT + os.pathsep + os.environ.get("PYTHONPATH", "")
# space-free Static League location (see rl/opponents._STATIC_DIR override)
os.environ["ORBITWARS_STATIC_DIR"] = f"{INPUT}/static_league"

def run():
    # --- the run (edit me, then `kaggle kernels push -p kaggle/runner`) ------
    args = [
        "--ckpt",   f"{INPUT}/rl/checkpoints/actor_critic_shaped_target_inbound.pt",
        "--pwin",   f"{INPUT}/rl/offline/cache/pwin_model.joblib",
        "--save",   f"{OUT}/league.pt",
        "--save-every", "10",
        "--workers", "4",
        "--iters", "40",
        "--games-per-iter", "32",
        "--horizon", "300",
        "--static-tiers", "600,800",
        "--strength-floor", "0.5",
    ]
    # ------------------------------------------------------------------------

    sys.argv = ["train_league", *args]
    from rl.train_league import main  # noqa: E402  (after sys.path setup)

    main()


if __name__ == "__main__":
    run()
