#!/usr/bin/env python
"""Kaggle kernel entry: train Orbit Wars BC from the uploaded cache dataset.

Attach two datasets:
  - yigitkayali/orbitwars-bc-code: staged repo code with rl/
  - yigitkayali/orbit-wars-bc: per-episode BC .npz cache shards under
    bc_train/f215b968b829196f/

The runner trains from cache shards only. It does not need raw replay JSONs and
does not rebuild cache data on Kaggle.
"""
import os
import shutil
import sys
import tarfile
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")
OWNER = "yigitkayali"
CODE_SLUG = "orbitwars-bc-code"
CACHE_SLUG = "orbit-wars-bc"
CODE_DATASET = INPUT_ROOT / CODE_SLUG
CODE_EXTRACTED = Path("/kaggle/working/orbitwars-bc-code")
BC_CACHE_DATASET = INPUT_ROOT / CACHE_SLUG
BC_CACHE_SIGNATURE = "41f295d7388e8872"
OUT = Path("/kaggle/working")


def _dataset_roots(slug):
    roots = [
        INPUT_ROOT / slug,
        INPUT_ROOT / "datasets" / OWNER / slug,
    ]
    for root in list(roots):
        versions = root / "versions"
        if versions.is_dir():
            roots.extend(
                p for p in sorted(versions.iterdir(), reverse=True)
                if p.is_dir()
            )
    return [p for p in dict.fromkeys(roots) if p.exists()]


def _is_flat_rl_package(path):
    return (path / "train_bc.py").is_file() and (path / "config.py").is_file()


def _materialize_flat_rl_package(path):
    target = CODE_EXTRACTED / "rl"
    if target.is_dir():
        return CODE_EXTRACTED
    CODE_EXTRACTED.mkdir(parents=True, exist_ok=True)
    print(f"[bc-runner] materializing flat rl package {path} -> {target}", flush=True)
    shutil.copytree(path, target, dirs_exist_ok=True)
    return CODE_EXTRACTED


def _find_or_unpack_code():
    if (CODE_EXTRACTED / "rl").is_dir():
        return CODE_EXTRACTED

    roots = _dataset_roots(CODE_SLUG)
    roots.extend(p for p in INPUT_ROOT.rglob("*") if p.is_dir())
    roots = sorted(dict.fromkeys(roots))
    for root in roots:
        if (root / "rl").is_dir():
            return root
        if _is_flat_rl_package(root):
            return _materialize_flat_rl_package(root)

    CODE_EXTRACTED.mkdir(parents=True, exist_ok=True)
    archives = []
    for root in roots:
        archives.extend(sorted(root.rglob("*.tar")))
    archives = sorted(dict.fromkeys(archives))
    for archive in archives:
        with tarfile.open(archive) as tf:
            names = tf.getnames()
            top = archive.stem
            has_top_dir = any(name.split("/", 1)[0] == top for name in names)
            target = CODE_EXTRACTED
            if top == "rl" and not has_top_dir:
                target = CODE_EXTRACTED / top
                target.mkdir(parents=True, exist_ok=True)
            print(f"[bc-runner] extracting {archive} -> {target}", flush=True)
            tf.extractall(target)
    if (CODE_EXTRACTED / "rl").is_dir():
        return CODE_EXTRACTED
    if _is_flat_rl_package(CODE_EXTRACTED):
        return _materialize_flat_rl_package(CODE_EXTRACTED)

    raise RuntimeError(_input_listing("Could not find staged rl/ package"))


def _has_npz_shards(path):
    return path.is_dir() and any(path.glob("*.npz"))


def _find_cache_dir():
    for root in _dataset_roots(CACHE_SLUG):
        for preferred in (
            root / "bc_train" / BC_CACHE_SIGNATURE,
            root / BC_CACHE_SIGNATURE,
            root,
        ):
            if _has_npz_shards(preferred):
                return preferred

    candidates = []
    if BC_CACHE_DATASET.exists():
        candidates.extend([
            BC_CACHE_DATASET,
            BC_CACHE_DATASET / "bc_train",
        ])
    candidates.extend(p for p in INPUT_ROOT.rglob("*") if p.is_dir())
    candidates = sorted(dict.fromkeys(candidates))
    for path in candidates:
        if _has_npz_shards(path):
            return path
    raise RuntimeError(_input_listing("Could not find orbit-wars-bc .npz shards"))


def _input_listing(message):
    lines = [message, "Kaggle input listing:"]
    if INPUT_ROOT.exists():
        for path in sorted(INPUT_ROOT.rglob("*"))[:200]:
            rel = path.relative_to(INPUT_ROOT)
            kind = "dir" if path.is_dir() else f"file {path.stat().st_size}B"
            lines.append(f"  {rel} ({kind})")
    return "\n".join(lines)


CODE_ROOT = _find_or_unpack_code()
CACHE_DIR = _find_cache_dir()
print(f"[bc-runner] code_root={CODE_ROOT}", flush=True)
print(f"[bc-runner] cache_dir={CACHE_DIR}", flush=True)

sys.path.insert(0, str(CODE_ROOT))
os.environ["PYTHONPATH"] = (
    str(CODE_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
)


def run():
    args = [
        "--from-cache",
        "--cache-dir", str(CACHE_DIR),
        "--cache-readonly",
        "--preload-cache",
        "--agent", "winning",
        "--hold-ratio", "0.25",
        "--test-frac", "0.25",
        "--epochs", "10",
        "--eval-every", "5",
        "--batch-size", "128",
        "--hidden", "128",
        "--torch-threads", "4",
        "--device", "cpu",
        "--save", str(OUT / "bc_policy.pt"),
        "--target-inbound",
    ]

    sys.argv = ["train_bc", *args]
    from rl.train_bc import main  # noqa: E402

    main()


if __name__ == "__main__":
    run()
