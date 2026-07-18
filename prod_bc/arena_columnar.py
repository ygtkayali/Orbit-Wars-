"""Columnar memmap feature store for the arena BC.

The dict-of-tiny-tensor record format (~13 small tensors x ~1M records) is slow
to load (unpickling 12M objects -> ~9 min) and can't be held in the ~13 GB RAM
of a Kaggle GPU instance. This stores the SAME features as a handful of big .npy
arrays, padded to a fixed `max_p`, so:

  - load is memory-mapped (lazy: pages stream in/out, fits any RAM),
  - a minibatch is a vectorized slice (no per-record Python collate),
  - holdout is a deterministic game-hash split.

Owned-planet labels are stored as fixed [N, P] arrays (launch / launch_target /
launch_amount) instead of ragged lists, so the batch collate is fully vectorized.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "archive"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prod_bc.arena_batch_featurize import featurize_batch, strength_counts  # noqa: E402
from prod_bc.arena_features import DP, DF, DG, DE                            # noqa: E402

_ARRAYS = ("planets", "edges", "pmask", "fleets", "fmask", "glob",
           "omask", "launch", "ltgt", "lamt", "weight", "game")

# Edges are stored as uint8 to halve store size + per-epoch I/O (the edges array
# is ~85% of the columnar store). Per-channel scale maps each edge feature into
# [0,1] before the 8-bit quantize; dequant in ColumnarDataset multiplies back.
# Channels: [eta_norm, dist_norm, reachable, need_norm, capturable]. All are
# <=1 except need_norm (=log1p(need)/log1p(100), exceeds 1 for >100-ship
# garrisons) which gets headroom 3.0 (covers ~1e5 ships). 1/255 resolution.
EDGE_Q_SCALE = (1.0, 1.0, 1.0, 3.0, 1.0)


def _game_hash(g):
    return int(hashlib.md5(str(g).encode()).hexdigest()[:15], 16)


def write_columnar(shards_dir, out_dir, folder=None, max_p=40, max_f=64, batch=512,
                   horizon=12, min_strength=0.4, min_games=5, shrink_k=10.0,
                   limit=None, device=None):
    os.makedirs(out_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sc = strength_counts(folder or shards_dir)
    # recursive: shards may sit directly in shards_dir or in per-day subdirs
    # (arena_shards/<MM-DD>/*.pt). "**" matches zero or more dirs, so this also
    # covers the flat layout.
    paths = sorted(glob.glob(os.path.join(shards_dir, "**", "*.pt"), recursive=True))
    if limit:
        paths = paths[:limit]

    # strong-seat filter + exact-N count (so we can pre-allocate the memmaps).
    by_players = {2: [], 4: []}
    N = 0
    for p in paths:
        sh = torch.load(p, weights_only=False)
        if sh["players"] not in by_players:
            continue
        any_keep = False
        for ex in sh["examples"]:
            strv, g = sc.get(ex["agent"], (0.0, 0))
            keep = (strv >= min_strength) and (g >= min_games)
            ex["_keep"] = keep
            if keep:
                ex["_w"] = float(ex["weight"]) * (g / (g + shrink_k))
                N += 1; any_keep = True
        if any_keep:
            by_players[sh["players"]].append(sh)
    print(f"[columnar] {len(by_players[2])} 2p + {len(by_players[4])} 4p games, "
          f"N<={N}, device={device}", flush=True)

    def mm(name, shape, dtype):
        return np.lib.format.open_memmap(os.path.join(out_dir, name + ".npy"),
                                         mode="w+", dtype=dtype, shape=(N,) + shape)
    a = {
        "planets": mm("planets", (max_p, DP), np.float16),
        "edges":   mm("edges", (max_p, max_p, DE), np.uint8),   # quantized; see EDGE_Q_SCALE
        "pmask":   mm("pmask", (max_p,), np.bool_),
        "fleets":  mm("fleets", (max_f, DF), np.float16),
        "fmask":   mm("fmask", (max_f,), np.bool_),
        "glob":    mm("glob", (DG,), np.float16),
        "omask":   mm("omask", (max_p,), np.bool_),
        "launch":  mm("launch", (max_p,), np.float16),
        "ltgt":    mm("ltgt", (max_p,), np.int16),
        "lamt":    mm("lamt", (max_p,), np.int8),
        "weight":  mm("weight", (), np.float32),
        "game":    mm("game", (), np.int64),
    }
    a["ltgt"][:] = -1; a["lamt"][:] = -1   # default "no launch" for non-launched rows
    edge_q = torch.tensor(EDGE_Q_SCALE, dtype=torch.float32)   # [DE] per-channel quantize scale

    off = skipped = 0
    t0 = time.time()
    for players, games in sorted(by_players.items()):
        for i in range(0, len(games), batch):
            recs = featurize_batch(games[i:i + batch], horizon, device)
            for r in recs:
                P = r["planets"].shape[0]
                if P > max_p:
                    skipped += 1; continue
                F = min(r["fleets"].shape[0], max_f)
                a["planets"][off, :P] = r["planets"].numpy()
                # quantize edges -> uint8 (per-channel scale, clamp to [0,1])
                eu = (r["edges"] / edge_q).clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
                a["edges"][off, :P, :P] = eu.numpy()
                a["pmask"][off, :P] = r["planet_mask"].numpy()
                a["fleets"][off, :F] = r["fleets"][:F].numpy()
                a["fmask"][off, :F] = r["fleet_mask"][:F].numpy()
                a["glob"][off] = r["glob"].numpy()
                a["omask"][off, :P] = r["owned_mask"].numpy()
                a["launch"][off, :P] = r["launch"].numpy()
                sr = r["src_rows"].numpy()
                if len(sr):
                    a["ltgt"][off, sr] = r["tgt_rows"].numpy().astype(np.int16)
                    a["lamt"][off, sr] = r["amount"].numpy().astype(np.int8)
                a["weight"][off] = r["weight"]
                a["game"][off] = _game_hash(r.get("game"))
                off += 1
            print(f"  {players}p batch {i//batch} -> {off}/{N} written "
                  f"({time.time()-t0:.0f}s)", flush=True)
    for arr in a.values():
        arr.flush()
    json.dump({"n": off, "alloc": N, "max_p": max_p, "max_f": max_f,
               "DP": DP, "DF": DF, "DG": DG, "DE": DE, "skipped": skipped,
               "edge_dtype": "uint8", "edge_scale": list(EDGE_Q_SCALE)},
              open(os.path.join(out_dir, "meta.json"), "w"))
    print(f"[columnar] wrote {off} records ({skipped} skipped P>{max_p}) -> {out_dir} "
          f"({time.time()-t0:.0f}s)", flush=True)


class ColumnarDataset:
    """Memmap-backed feature store; vectorized batch slicing."""

    def __init__(self, out_dir):
        self.meta = json.load(open(os.path.join(out_dir, "meta.json")))
        self.n = self.meta["n"]
        def load(name):
            return np.load(os.path.join(out_dir, name + ".npy"), mmap_mode="r")[:self.n]
        self.a = {name: load(name) for name in _ARRAYS}
        # uint8-edge stores carry edge_scale; dequant = u8/255*scale. Old fp16
        # stores have no edge_dtype -> _edge_deq stays None (values used as-is).
        if self.meta.get("edge_dtype") == "uint8":
            scale = torch.tensor(self.meta.get("edge_scale", [1.0] * self.meta["DE"]))
            self._edge_deq = scale / 255.0
        else:
            self._edge_deq = None

    def split(self, holdout_frac, seed):
        """Deterministic game-disjoint split: (game_hash + seed) % 1000 < frac*1000."""
        thr = int(holdout_frac * 1000)
        bucket = (self.a["game"].astype(np.int64) + int(seed)) % 1000
        hold = bucket < thr
        idx = np.arange(self.n)
        return idx[~hold], idx[hold]

    def collate(self, idx, hold_keep, device):
        idx = np.asarray(idx)
        g = self.a
        tf = lambda name: torch.from_numpy(np.array(g[name][idx]))   # fancy-index -> copy
        planets = tf("planets").float(); edges = tf("edges").float()
        if self._edge_deq is not None:
            edges = edges * self._edge_deq            # uint8 -> normalized edge features
        pmask = tf("pmask"); fleets = tf("fleets").float(); fmask = tf("fmask")
        glob = tf("glob").float(); omask = tf("omask"); launch = tf("launch")
        ltgt = tf("ltgt").long(); lamt = tf("lamt").long(); weight = tf("weight").float()
        # owned-planet rows -> folded {HOLD|target} labels (vectorized)
        o_b, o_src = omask.nonzero(as_tuple=True)
        is_launch = launch[o_b, o_src] > 0.5
        o_label = torch.where(is_launch, 1 + ltgt[o_b, o_src], torch.zeros_like(o_b))
        o_amt = lamt[o_b, o_src]
        o_w = weight[o_b]
        if hold_keep is not None and hold_keep < 1.0 and o_label.numel():
            holds = o_label == 0
            keep = (~holds) | (torch.rand(o_label.shape[0]) < hold_keep)
            o_w = o_w.clone(); o_w[holds & keep] /= hold_keep
            o_b, o_src, o_label, o_amt, o_w = (o_b[keep], o_src[keep], o_label[keep],
                                               o_amt[keep], o_w[keep])
        out = {"planets": planets, "planet_mask": pmask, "fleets": fleets,
               "fleet_mask": fmask, "glob": glob, "edges": edges,
               "o_b": o_b, "o_src": o_src, "o_label": o_label, "o_amt": o_amt, "o_w": o_w}
        if device != "cpu":
            out = {k: v.to(device) for k, v in out.items()}
        return out


# state-level tensors (one row per featurized state) vs owned-row tensors
# (one row per owned planet, indexed back into states by o_b) -- used when
# concatenating per-store collate outputs in MultiColumnarDataset.
_STATE_KEYS = ("planets", "planet_mask", "fleets", "fleet_mask", "glob", "edges")
_ROW_KEYS = ("o_src", "o_label", "o_amt", "o_w")


class MultiColumnarDataset:
    """Concatenation of several ColumnarDataset stores (one per day) behind a
    single index space. Stores stay memmap-backed (no RAM blow-up, no merge to
    disk); a batch is collated per-store on CPU then stitched, with `o_b`
    offset so owned-rows still point at the right state in the merged batch."""

    def __init__(self, out_dirs):
        out_dirs = list(out_dirs)
        if not out_dirs:
            raise ValueError("MultiColumnarDataset needs at least one store dir")
        self.stores = [ColumnarDataset(d) for d in out_dirs]
        m0 = self.stores[0].meta
        for d, s in zip(out_dirs[1:], self.stores[1:]):
            for k in ("max_p", "max_f", "DP", "DF", "DG", "DE"):
                if s.meta[k] != m0[k]:
                    raise ValueError(
                        f"columnar store {d} has {k}={s.meta[k]} != {m0[k]} "
                        f"(featurize all days with identical args)")
        self.meta = dict(m0)
        self.sizes = [s.n for s in self.stores]
        self.offsets = np.cumsum([0] + self.sizes)   # store boundaries in global idx
        self.n = int(self.offsets[-1])
        self.meta["n"] = self.n

    def split(self, holdout_frac, seed):
        """Per-store game-disjoint split, lifted to the global index space."""
        tr, ho = [], []
        for si, s in enumerate(self.stores):
            t, h = s.split(holdout_frac, seed)
            off = self.offsets[si]
            tr.append(t + off); ho.append(h + off)
        return np.concatenate(tr), np.concatenate(ho)

    def collate(self, idx, hold_keep, device):
        idx = np.asarray(idx)
        store_of = np.searchsorted(self.offsets, idx, side="right") - 1
        parts = []
        for si, s in enumerate(self.stores):
            sel = idx[store_of == si]
            if not len(sel):
                continue
            parts.append(s.collate(sel - self.offsets[si], hold_keep, "cpu"))
        out = parts[0] if len(parts) == 1 else self._stitch(parts)
        if device != "cpu":
            out = {k: v.to(device) for k, v in out.items()}
        return out

    @staticmethod
    def _stitch(parts):
        out = {k: torch.cat([p[k] for p in parts], 0) for k in _STATE_KEYS}
        out.update({k: torch.cat([p[k] for p in parts], 0) for k in _ROW_KEYS})
        o_b, base = [], 0
        for p in parts:
            o_b.append(p["o_b"] + base)
            base += p["planets"].shape[0]
        out["o_b"] = torch.cat(o_b, 0)
        return out


def main():
    ap = argparse.ArgumentParser(description="Write a columnar memmap feature store")
    ap.add_argument("--shards", default=os.path.join(ROOT, "prod_bc", "data", "arena_shards"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prod_bc", "data", "arena_col"))
    ap.add_argument("--folder", default=os.path.join(ROOT, "orbit-wars-episodes-06-12"))
    ap.add_argument("--max-p", type=int, default=40)
    ap.add_argument("--max-f", type=int, default=64)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--min-strength", type=float, default=0.4)
    ap.add_argument("--min-games", type=int, default=5)
    ap.add_argument("--shrink-k", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    write_columnar(args.shards, args.out, folder=args.folder, max_p=args.max_p,
                   max_f=args.max_f, batch=args.batch, horizon=args.horizon,
                   min_strength=args.min_strength, min_games=args.min_games,
                   shrink_k=args.shrink_k, limit=args.limit)


if __name__ == "__main__":
    main()
