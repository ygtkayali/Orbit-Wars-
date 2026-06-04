"""Shared per-episode featurization with content-keyed parquet caching.

Both Phi_win (`fit_pwin`) and the BC probe (`bc_dataset`) featurize each replay
independently, so the expensive `iter_records -> GameState -> TacticalView ->
features` loop is the same orchestration with a different per-row builder. This
module owns that orchestration:

- one parquet per (episode-content, feature-signature) under `cache/feats/<sub>/`,
- only cache misses are (re)computed -- adding N new replays featurizes only
  those N, and a feature change auto-invalidates via the signature in the key,
- the first build's misses run in a `ProcessPoolExecutor` since episodes are
  independent.

Each caller supplies a module-level `featurize_path(path) -> DataFrame` (picklable
so it can cross the process pool). `build_dataset` returns the concatenation of
every episode's cached frame, identical in shape to the old monolithic builders.
"""
import concurrent.futures as cf
import glob
import hashlib
import os

_CACHE_ROOT = os.path.join(os.path.dirname(__file__), "cache", "feats")


def episode_key(path, signature):
    """Content hash of one replay file under a feature signature.

    Keyed by (basename, size, mtime, signature) so identical content reuses the
    cache and any edit or feature-version bump misses it."""
    st = os.stat(path)
    raw = f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}:{signature}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _cache_path(cache_dir, path, signature):
    return os.path.join(cache_dir, episode_key(path, signature) + ".parquet")


def _featurize_to_cache(args):
    """Pool worker: featurize one episode and write its parquet. Returns the
    cache path on success, or None if the episode produced no rows."""
    path, cache_path, featurize_path = args
    df = featurize_path(path)
    if df is None or len(df) == 0:
        return None
    df.to_parquet(cache_path)
    return cache_path


def build_dataset(folder, signature, featurize_path, subdir,
                  max_workers=4, use_cache=True):
    """Featurize every `*.json` in `folder` via `featurize_path(path)->DataFrame`,
    caching one parquet per episode keyed by (content, `signature`).

    Only cache misses are computed; when more than one episode is missing they
    run in a process pool (`max_workers`, set 1 to force serial). Returns the
    row-concatenation of all non-empty episode frames, or an empty DataFrame.

    `featurize_path` must be a module-level (picklable) callable; `signature`
    must encode the feature version and any builder params that change the rows
    (e.g. agent_filter / n_neg / seed for the BC probe)."""
    import pandas as pd

    cache_dir = os.path.join(_CACHE_ROOT, subdir)
    os.makedirs(cache_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(folder, "*.json")))
    cache_of = {p: _cache_path(cache_dir, p, signature) for p in paths}
    todo = [p for p in paths
            if not (use_cache and os.path.exists(cache_of[p]))]

    if todo:
        jobs = [(p, cache_of[p], featurize_path) for p in todo]
        if max_workers and max_workers > 1 and len(jobs) > 1:
            with cf.ProcessPoolExecutor(max_workers=max_workers) as ex:
                list(ex.map(_featurize_to_cache, jobs))
        else:
            for job in jobs:
                _featurize_to_cache(job)

    frames = [pd.read_parquet(cache_of[p]) for p in paths
              if os.path.exists(cache_of[p])]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
