#!/usr/bin/env python
"""Download N episode files from a Kaggle dataset, skipping episodes already present.

Run inside the conda `base` env (where kaggle credentials at ~/.kaggle/kaggle.json
are set up). The kaggle CLI's per-file downloader is broken in the installed version
(it misnames the output and crashes on its resume path), so this fetches each file
directly from the Kaggle REST API; the kaggle library is only used to list files.
Installs `kagglehub` on demand if it isn't available.

Usage:
    python tools/download_episodes.py -n 50
    python tools/download_episodes.py -n 50 --players 2 --workers 8
    python tools/download_episodes.py -n 50 --player-name typeIIIfairy --exclude-player-name "Isaiah @ Tufa Labs"
    python tools/download_episodes.py -n 100 --dataset kaggle/orbit-wars-episodes-2026-06-02
"""
import argparse
import collections
import concurrent.futures
import email.utils
import importlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone

DEFAULT_DATASET = "kaggle/orbit-wars-episodes-2026-06-04"
DEFAULT_OUTPUT = "orbit-wars-episodes-2026-06-02"
DEFAULT_PLAYER_NAME = "typeIIIfairy"
DEFAULT_EXCLUDED_PLAYER_NAME = "Isaiah @ Tufa Labs"
KAGGLE_JSON = os.path.expanduser("~/.kaggle/kaggle.json")
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/{dataset}/{file_name}"
VALID_PLAYER_COUNTS = (2, 4)
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


def ensure_package(name, required=True):
    """Import `name`, pip-installing it into the current interpreter if missing.

    With required=False, an install or import failure is reported but not fatal
    (used for kagglehub, which we install on request but don't depend on).
    """
    try:
        return importlib.import_module(name)
    except ImportError:
        print(f"[setup] {name} not found, installing...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "--quiet", name])
            return importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            if required:
                raise
            print(f"[warn] {name} unavailable ({exc}); continuing without it.")
            return None


def iter_dataset_files(api, dataset):
    """Yield every file name in the dataset, following pagination."""
    page_token = None
    while True:
        resp = api.dataset_list_files(dataset, page_token=page_token)
        for f in resp.files:
            yield f.name
        page_token = resp.next_page_token
        if not page_token:
            break


def load_credentials():
    """Read the Kaggle username/key from ~/.kaggle/kaggle.json."""
    with open(KAGGLE_JSON) as fh:
        cfg = json.load(fh)
    return (cfg["username"], cfg["key"])


def episode_id_from_name(name):
    """Return numeric episode id from '<id>.json', or None."""
    stem, ext = os.path.splitext(name)
    if ext != ".json" or not stem.isdigit():
        return None
    return int(stem)


def latest_episode_id(names):
    """Highest numeric episode id in an output folder listing."""
    ids = [episode_id_from_name(name) for name in names]
    ids = [episode_id for episode_id in ids if episode_id is not None]
    return max(ids) if ids else None


def episode_player_count(episode):
    """Return the number of agents in an episode replay."""
    candidates = []
    info_agents = episode.get("info", {}).get("Agents")
    if isinstance(info_agents, list):
        candidates.append(len(info_agents))
    for key in ("rewards", "statuses"):
        value = episode.get(key)
        if isinstance(value, list):
            candidates.append(len(value))
    steps = episode.get("steps")
    if isinstance(steps, list) and steps and isinstance(steps[0], list):
        candidates.append(len(steps[0]))

    counts = {count for count in candidates if count in VALID_PLAYER_COUNTS}
    if len(counts) == 1:
        return counts.pop()
    if not counts:
        raise ValueError("could not determine player count")
    raise ValueError(f"conflicting player counts: {sorted(counts)}")


def episode_file_player_count(path):
    """Return the number of agents in an episode replay file."""
    with open(path) as fh:
        return episode_player_count(json.load(fh))


def episode_team_names(episode):
    """Return exact team names from info.TeamNames."""
    names = episode.get("info", {}).get("TeamNames")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("could not read info.TeamNames")
    return names


def inspect_episode_file(path, players, selected_names, excluded_names):
    """Return filter inspection data for one replay file."""
    with open(path) as fh:
        episode = json.load(fh)

    player_count = episode_player_count(episode) if players is not None else None
    team_names = episode_team_names(episode) if selected_names or excluded_names else None

    if players is not None and player_count != players:
        return False, "player_count", player_count, team_names
    if selected_names and not any(name in team_names for name in selected_names):
        return False, "selected_player", player_count, team_names
    if excluded_names and any(name in team_names for name in excluded_names):
        return False, "excluded_player", player_count, team_names
    return True, None, player_count, team_names


def remove_paths(paths):
    """Remove downloaded files that do not match the requested filter."""
    for path in paths:
        if os.path.isfile(path):
            os.remove(path)


def episode_path_from_download(paths):
    """Return the replay JSON path from a downloaded payload."""
    json_paths = [path for path in paths if path.endswith(".json") and os.path.isfile(path)]
    if len(json_paths) == 1:
        return json_paths[0]
    if not json_paths:
        raise ValueError("download did not contain an episode JSON file")
    raise ValueError(f"download contained multiple episode JSON files: {json_paths}")


def move_paths(paths, output_dir):
    """Move staged episode files into the output folder."""
    moved = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        dst = os.path.join(output_dir, os.path.basename(path))
        shutil.move(path, dst)
        moved.append(dst)
    return moved


def retry_after_seconds(value):
    """Parse a Retry-After header value into seconds, if possible."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        retry_at = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())


def retry_delay(response, attempt, base_delay, max_delay):
    """Return the delay before retrying a rate-limited or transient request."""
    header_delay = retry_after_seconds(response.headers.get("Retry-After"))
    if header_delay is not None:
        return min(max_delay, header_delay)
    exponential = min(max_delay, base_delay * (2 ** attempt))
    return exponential + random.uniform(0.0, min(1.0, exponential * 0.1))


def download_one(session, auth, dataset, file_name, output_dir,
                 retries, retry_base_delay, retry_max_delay, request_delay):
    """Fetch a single dataset file via the REST API, unzipping if served as a zip."""
    url = DOWNLOAD_URL.format(dataset=dataset, file_name=file_name)
    if request_delay > 0:
        time.sleep(request_delay)
    for attempt in range(retries + 1):
        resp = session.get(url, auth=auth, allow_redirects=True)
        if resp.status_code not in RETRY_STATUS_CODES or attempt >= retries:
            break
        delay = retry_delay(resp, attempt, retry_base_delay, retry_max_delay)
        print(
            f"[wait] {file_name}: HTTP {resp.status_code}; "
            f"retry {attempt + 1}/{retries} in {delay:.1f}s",
            flush=True,
        )
        time.sleep(delay)
    resp.raise_for_status()
    content = resp.content
    # Large files may come back zipped; a single .json comes back raw.
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            zf.extractall(output_dir)
            return [
                os.path.join(output_dir, name)
                for name in zf.namelist()
                if not name.endswith("/")
            ]
    else:
        path = os.path.join(output_dir, file_name)
        with open(path, "wb") as out:
            out.write(content)
        return [path]


def download_and_inspect(auth, dataset, file_name, players,
                         selected_names, excluded_names, tmp_parent,
                         retries, retry_base_delay, retry_max_delay, request_delay):
    """Download into a temp dir and return inspection data for the main thread."""
    import requests

    tmp_dir = tempfile.mkdtemp(prefix="orbit-wars-episode-", dir=tmp_parent)
    try:
        session = requests.Session()
        paths = download_one(
            session, auth, dataset, file_name, tmp_dir,
            retries, retry_base_delay, retry_max_delay, request_delay)
        player_count, team_names = None, None
        matches, filter_reason = True, None
        if players is not None or selected_names or excluded_names:
            episode_path = episode_path_from_download(paths)
            matches, filter_reason, player_count, team_names = inspect_episode_file(
                episode_path, players, selected_names, excluded_names)
        return {
            "name": file_name,
            "tmp_dir": tmp_dir,
            "paths": paths,
            "player_count": player_count,
            "team_names": team_names,
            "matches": matches,
            "filter_reason": filter_reason,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {
            "name": file_name,
            "tmp_dir": None,
            "paths": [],
            "player_count": None,
            "team_names": None,
            "matches": False,
            "filter_reason": "error",
            "error": repr(exc),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-n", "--num", type=int, required=True,
                        help="Number of new episode files to download.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help=f"Kaggle dataset slug (default: {DEFAULT_DATASET}).")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"Output folder (default: {DEFAULT_OUTPUT}).")
    parser.add_argument("--players", type=int, choices=VALID_PLAYER_COUNTS,
                        help="Only keep downloaded episodes with this player count.")
    parser.add_argument("--player-name", action="append", dest="player_names",
                        metavar="NAME",
                        help=f"Only keep episodes where info.TeamNames contains NAME. "
                             f"May be repeated. Default: {DEFAULT_PLAYER_NAME!r}.")
    parser.add_argument("--no-player-name-filter", action="store_true",
                        help="Disable the default selected-player name filter.")
    parser.add_argument("--exclude-player-name", action="append", dest="exclude_player_names",
                        metavar="NAME",
                        help=f"Reject episodes where any info.TeamNames entry matches NAME. "
                             f"May be repeated. Default: {DEFAULT_EXCLUDED_PLAYER_NAME!r}.")
    parser.add_argument("--no-exclude-player-name-filter", action="store_true",
                        help="Disable the default excluded-player name filter.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent per-file downloads (default: 1).")
    parser.add_argument("--tmp-dir",
                        help="Directory for temporary per-file staging.")
    parser.add_argument("--scan-all", action="store_true",
                        help="Scan/download missing files before the latest installed episode id.")
    parser.add_argument("--retries", type=int, default=6,
                        help="Retries per file for Kaggle 429/5xx responses (default: 6).")
    parser.add_argument("--retry-base-delay", type=float, default=5.0,
                        help="Initial retry backoff in seconds (default: 5).")
    parser.add_argument("--retry-max-delay", type=float, default=120.0,
                        help="Maximum retry backoff in seconds (default: 120).")
    parser.add_argument("--request-delay", type=float, default=0.0,
                        help="Sleep before each file request to throttle downloads (default: 0).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.retries < 0:
        parser.error("--retries must be >= 0")
    if args.retry_base_delay < 0:
        parser.error("--retry-base-delay must be >= 0")
    if args.retry_max_delay < 0:
        parser.error("--retry-max-delay must be >= 0")
    if args.request_delay < 0:
        parser.error("--request-delay must be >= 0")
    selected_names = [] if args.no_player_name_filter else (
        args.player_names if args.player_names is not None else [DEFAULT_PLAYER_NAME])
    excluded_names = [] if args.no_exclude_player_name_filter else (
        args.exclude_player_names
        if args.exclude_player_names is not None
        else [DEFAULT_EXCLUDED_PLAYER_NAME])

    # Honor the request to have kagglehub available; download itself uses the kaggle API,
    # so a broken/incompatible kagglehub must not block the real work.
    ensure_package("kagglehub", required=False)

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()

    auth = load_credentials()

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    tmp_parent = os.path.abspath(args.tmp_dir) if args.tmp_dir else None
    if tmp_parent is not None:
        os.makedirs(tmp_parent, exist_ok=True)
    existing = set(os.listdir(output_dir))
    episode_count = sum(1 for name in existing if name.endswith(".json"))
    latest_id = latest_episode_id(existing)
    print(f"[info] {episode_count} episode(s) already in {output_dir}")
    if latest_id is not None and not args.scan_all:
        print(f"[info] continuing after latest installed episode id {latest_id}")
    if selected_names:
        print(f"[info] keeping episodes with any TeamNames in {selected_names}")
    if excluded_names:
        print(f"[info] rejecting episodes with any TeamNames in {excluded_names}")

    downloaded = 0
    scanned = 0
    filtered_downloaded = collections.Counter()
    pending = set()
    names = iter_dataset_files(api, args.dataset)

    def submit_next(executor):
        nonlocal scanned
        for name in names:
            scanned += 1
            if name in existing:
                continue
            if latest_id is not None and not args.scan_all:
                episode_id = episode_id_from_name(name)
                if episode_id is not None and episode_id <= latest_id:
                    continue
            fut = executor.submit(
                download_and_inspect, auth, args.dataset, name, args.players,
                selected_names, excluded_names, tmp_parent,
                args.retries, args.retry_base_delay, args.retry_max_delay,
                args.request_delay)
            pending.add(fut)
            return True
        return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        while len(pending) < args.workers and downloaded + len(pending) < args.num:
            if not submit_next(executor):
                break
        while pending and downloaded < args.num:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                result = fut.result()
                tmp_dir = result["tmp_dir"]
                try:
                    if result["error"] is not None:
                        raise RuntimeError(
                            f"failed to download {result['name']}: {result['error']}")
                    if not result["matches"]:
                        filtered_downloaded[result["filter_reason"] or "unknown"] += 1
                        continue
                    if downloaded >= args.num:
                        continue
                    moved = move_paths(result["paths"], output_dir)
                    existing.update(os.path.basename(path) for path in moved)
                    downloaded += 1
                    print(f"[get ] ({downloaded}/{args.num}) {result['name']}")
                finally:
                    if tmp_dir is not None:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
            while pending and downloaded >= args.num:
                pending.pop().cancel()
            while len(pending) < args.workers and downloaded + len(pending) < args.num:
                if not submit_next(executor):
                    break

    final_episode_count = sum(1 for name in existing if name.endswith(".json"))
    print(f"\n[done] downloaded {downloaded} new file(s) "
          f"(scanned {scanned} dataset entries); folder now holds {final_episode_count}.")
    if args.players is not None:
        print(f"[info] filtered {filtered_downloaded['player_count']} newly inspected "
              f"non-{args.players}p file(s).")
    if selected_names:
        print(f"[info] filtered {filtered_downloaded['selected_player']} newly inspected "
              "file(s) without a selected TeamNames match.")
    if excluded_names:
        print(f"[info] filtered {filtered_downloaded['excluded_player']} newly inspected "
              "file(s) with an excluded TeamNames match.")
    if downloaded < args.num:
        print(f"[note] requested {args.num} but only {downloaded} new episode(s) "
              f"were available (rest already present).")


if __name__ == "__main__":
    main()
