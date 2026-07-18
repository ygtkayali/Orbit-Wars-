"""Learned board value V(s) = P(win | s) from the human-game replays (GPT idea #2).

Orbit Wars' equivalent of a chess board evaluator, trained on REAL competition games
instead of self-play. Each saved replay (`orbit-wars-episodes-*/<id>.json`) carries a
per-seat terminal `rewards` vector, so every (state, seat) is labelled by whether that
seat went on to WIN. A DeepSets net is fit to predict that win probability.

Why this and not the PPO critic: the PPO critic is warm-started on SELF-PLAY returns, so
its value is "P(win) against a copy of me". This V is fit to the human field's outcomes,
so `V(s_{t+1}) - V(s_t)` measures whether a move raised the *human-field* win probability
— a win-DERIVED signal (was the move good?), not an act count. Intended uses (all later,
this module only BUILDS + EVALUATES V): PBRS potential Phi=V / dense shaping, PPO critic
init, and checkpoint evaluation (a candidate faithful compass). Standalone — it does not
touch the RL training loop.

NOTE: this carries its OWN featurizer on purpose — `prod_rl.critic.featurize` (the kaggle-
obs path) is stale (fills 8 of its PLANET_DIM=10 channels) and is not on any live path.

Run:
  python -m prod_rl.win_value --dirs "orbit-wars-episodes-06-1*" --max-games 4000 \
      --stride 5 --epochs 8 --out prod_rl/checkpoints/win_value.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

WORLD_SCALE = 50.0       # ROTATION_RADIUS_LIMIT — coordinate normaliser (== critic.py)
SHIP_SCALE = 100.0
PLANET_DIM = 8
GLOB_DIM = 11
TOTAL_TURNS = 500


# ------------------------------- featurizer ----------------------------------

def featurize(obs, player):
    """Raw per-seat kaggle obs -> (planets [P,8] f32, mask [P] bool, glob [11] f32).

    Planet tuple: (id, owner, x, y, radius, ships, production); neutral owner == -1.
    Fleet tuple:  (id, owner, x, y, angle, from_planet_id, ships)."""
    planets = obs.get("planets") or []
    fleets = obs.get("fleets") or []
    comet_ids = set(obs.get("comet_planet_ids") or [])
    turn = int(obs.get("step", 0))
    P = len(planets)
    feats = np.zeros((P, PLANET_DIM), dtype=np.float32)
    mask = np.zeros(P, dtype=bool)
    for i, p in enumerate(planets):
        owner = p[1]
        mask[i] = True
        feats[i] = (
            float(owner == player),
            float(owner not in (player, -1)),
            float(owner == -1),
            float(p[0] in comet_ids),
            math.log1p(float(p[5])) / math.log1p(SHIP_SCALE),
            float(p[6]) / 5.0,
            float(p[2]) / WORLD_SCALE,
            float(p[3]) / WORLD_SCALE,
        )

    def _ships(items, idx, mine):
        return sum(float(it[idx]) for it in items
                   if (it[1] == player) == mine and it[1] != -1)

    my_ships = sum(float(p[5]) for p in planets if p[1] == player) \
        + sum(float(f[6]) for f in fleets if f[1] == player)
    en_ships = sum(float(p[5]) for p in planets if p[1] not in (player, -1)) \
        + sum(float(f[6]) for f in fleets if f[1] not in (player, -1))
    my_pl = sum(1 for p in planets if p[1] == player)
    en_pl = sum(1 for p in planets if p[1] not in (player, -1))
    neu_pl = sum(1 for p in planets if p[1] == -1)
    my_prod = sum(float(p[6]) for p in planets if p[1] == player)
    en_prod = sum(float(p[6]) for p in planets if p[1] not in (player, -1))
    tot = max(1, P)
    glob = np.array([
        turn / TOTAL_TURNS,
        math.log1p(my_ships) / math.log1p(1000.0),
        math.log1p(en_ships) / math.log1p(1000.0),
        (my_ships - en_ships) / max(1.0, my_ships + en_ships),
        my_pl / tot, en_pl / tot, neu_pl / tot,
        (my_pl - en_pl) / max(1, my_pl + en_pl),
        math.log1p(my_prod) / math.log1p(200.0),
        math.log1p(en_prod) / math.log1p(200.0),
        (my_prod - en_prod) / max(1.0, my_prod + en_prod),
    ], dtype=np.float32)
    return feats, mask, glob


# --------------------------------- model -------------------------------------

class WinValueNet(nn.Module):
    """DeepSets P(win) net (same shape family as ShapedCritic): planet MLP -> masked
    mean+max pool ++ glob -> MLP -> a single WIN LOGIT (sigmoid for probability)."""

    def __init__(self, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.planet_enc = nn.Sequential(
            nn.Linear(PLANET_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + GLOB_DIM, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, planets, mask, glob):
        emb = self.planet_enc(planets)
        m = mask.unsqueeze(-1).to(emb.dtype)
        mean = (emb * m).sum(1) / m.sum(1).clamp(min=1.0)
        neg = torch.finfo(emb.dtype).min
        mx = emb.masked_fill(~mask.unsqueeze(-1), neg).amax(1)
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return self.head(torch.cat([mean, mx, glob], -1)).squeeze(-1)   # win logit


# ------------------------------- extraction ----------------------------------

def _winner_label(rewards, p):
    """1.0 if seat p is the unique top-reward seat, else 0.0; None if it's a draw
    (tied max) so the whole game is dropped — keeps the win/loss target clean."""
    m = max(rewards)
    if rewards.count(m) > 1:
        return None
    return 1.0 if rewards[p] == m else 0.0


def extract(dirs, *, max_games=4000, stride=5, max_states=600_000, seed=0, verbose=True):
    """Glob replays from `dirs`, subsample steps by `stride`, featurize every (state,
    seat), label by terminal outcome. Returns padded tensors + a per-state GAME index
    (for a leak-free game-grouped split)."""
    paths = []
    for d in dirs:
        paths += glob.glob(d if d.endswith(".json") else os.path.join(d, "*.json"))
    paths = sorted(set(paths))
    np.random.default_rng(seed).shuffle(paths)
    if max_games:
        paths = paths[:max_games]

    feats_l, mask_l, glob_l, lab_l, game_l = [], [], [], [], []
    n_games = n_drop = 0
    Pmax = 0
    for gi, path in enumerate(paths):
        try:
            d = json.load(open(path))
        except (OSError, ValueError):
            n_drop += 1
            continue
        steps = d.get("steps") or []
        rewards = d.get("rewards") or []
        if len(steps) < 2 or not rewards or any(r is None for r in rewards):
            n_drop += 1
            continue
        players = len(steps[0])
        if len(rewards) != players:
            n_drop += 1
            continue
        used = False
        for i in range(0, len(steps), stride):
            for p in range(players):
                lab = _winner_label(rewards, p)
                if lab is None:
                    break
                obs = steps[i][p].get("observation")
                if not obs or not obs.get("planets"):
                    continue
                f, m, g = featurize(obs, p)
                feats_l.append(f); mask_l.append(m); glob_l.append(g)
                lab_l.append(lab); game_l.append(n_games)
                Pmax = max(Pmax, f.shape[0])
                used = True
        if used:
            n_games += 1
        if len(lab_l) >= max_states:
            break
        if verbose and (gi + 1) % 500 == 0:
            print(f"[win_value] scanned {gi + 1} files, {len(lab_l)} states", flush=True)

    N = len(lab_l)
    if N == 0:
        raise SystemExit("no states extracted — check --dirs")
    planets = np.zeros((N, Pmax, PLANET_DIM), dtype=np.float32)
    pmask = np.zeros((N, Pmax), dtype=bool)
    for i, (f, m) in enumerate(zip(feats_l, mask_l)):
        planets[i, :f.shape[0]] = f
        pmask[i, :m.shape[0]] = m
    out = {
        "planets": torch.from_numpy(planets),
        "mask": torch.from_numpy(pmask),
        "glob": torch.from_numpy(np.stack(glob_l)),
        "label": torch.tensor(lab_l, dtype=torch.float32),
        "game": torch.tensor(game_l, dtype=torch.long),
        "turn_frac": torch.tensor([g[0] for g in glob_l], dtype=torch.float32),
    }
    print(f"[win_value] extracted {N} states from {n_games} games "
          f"(Pmax={Pmax}, dropped {n_drop} files, win-rate {float(np.mean(lab_l)):.3f})",
          flush=True)
    return out


# ------------------------------- train / eval --------------------------------

def _auc(y_true, y_score):
    """ROC-AUC via the Mann-Whitney rank statistic (no sklearn dependency)."""
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    pos = y_true > 0.5
    n_pos = int(pos.sum()); n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    csum = np.cumsum(counts)
    avg = {}
    start = 0
    for k, c in enumerate(counts):
        avg[k] = (start + 1 + start + c) / 2.0
        start += c
    ranks = np.array([avg[inv[i]] for i in range(len(y_score))])
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def train(data, *, hidden=128, epochs=8, batch=512, lr=3e-4, wd=1e-2, val_frac=0.1,
          device="cpu", seed=0):
    rng = np.random.default_rng(seed)
    games = data["game"].numpy()
    uniq = np.unique(games)
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_games = set(uniq[:n_val].tolist())
    is_val = np.array([g in val_games for g in games])
    tr_idx = np.nonzero(~is_val)[0]
    va_idx = np.nonzero(is_val)[0]
    print(f"[win_value] split: {len(tr_idx)} train / {len(va_idx)} val states "
          f"({len(uniq) - n_val}/{n_val} games)", flush=True)

    P = data["planets"].to(device); M = data["mask"].to(device)
    G = data["glob"].to(device); Y = data["label"].to(device)
    net = WinValueNet(hidden=hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    pos = float(Y[tr_idx].mean().clamp(1e-3, 1 - 1e-3))
    pos_weight = torch.tensor((1 - pos) / pos, device=device)   # balance win/loss
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def evaluate():
        net.eval()
        with torch.no_grad():
            logits = []
            for s in range(0, len(va_idx), 4096):
                bi = torch.as_tensor(va_idx[s:s + 4096], device=device)
                logits.append(net(P[bi], M[bi], G[bi]).cpu())
            logit = torch.cat(logits).numpy()
        prob = 1 / (1 + np.exp(-logit))
        y = Y[va_idx].cpu().numpy()
        auc = _auc(y, prob)
        acc = float(((prob > 0.5) == (y > 0.5)).mean())
        brier = float(np.mean((prob - y) ** 2))
        return auc, acc, brier, prob, y

    for ep in range(epochs):
        net.train()
        order = rng.permutation(tr_idx)
        tot = 0.0
        for s in range(0, len(order), batch):
            bi = torch.as_tensor(order[s:s + batch], device=device)
            loss = lossf(net(P[bi], M[bi], G[bi]), Y[bi])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(bi)
        auc, acc, brier, _, _ = evaluate()
        print(f"[win_value] ep{ep} train_bce={tot / len(order):.4f} "
              f"val_AUC={auc:.3f} acc={acc:.3f} brier={brier:.3f}", flush=True)

    auc, acc, brier, prob, y = evaluate()
    # sanity: P(win) for EVENTUAL WINNERS should sharpen as the game progresses.
    tf = data["turn_frac"].numpy()[va_idx]
    win = y > 0.5
    for lo, hi, name in ((0.0, 0.33, "early"), (0.33, 0.66, "mid"), (0.66, 1.01, "late")):
        seg = win & (tf >= lo) & (tf < hi)
        if seg.any():
            print(f"[win_value]   winners' mean P(win) {name} game = {prob[seg].mean():.3f}",
                  flush=True)
    return net, {"val_auc": auc, "val_acc": acc, "val_brier": brier}


def main():
    ap = argparse.ArgumentParser(description="learned board value V(s)=P(win|s) from replays")
    ap.add_argument("--dirs", nargs="+", default=["orbit-wars-episodes-06-1*"],
                    help="replay dirs or globs (each *.json carries per-seat rewards)")
    ap.add_argument("--max-games", type=int, default=4000)
    ap.add_argument("--stride", type=int, default=5, help="sample every Nth game step")
    ap.add_argument("--max-states", type=int, default=600_000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--cache", default=None, help="optional .pt to save/load extracted data")
    ap.add_argument("--out", default="prod_rl/checkpoints/win_value.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cpu":
        torch.set_num_threads(4)

    t0 = time.time()
    if args.cache and os.path.exists(args.cache):
        print(f"[win_value] loading cached data {args.cache}", flush=True)
        data = torch.load(args.cache, weights_only=False)
    else:
        data = extract(args.dirs, max_games=args.max_games, stride=args.stride,
                       max_states=args.max_states, seed=args.seed)
        if args.cache:
            torch.save(data, args.cache)
    print(f"[win_value] data ready in {time.time() - t0:.0f}s", flush=True)

    net, metrics = train(data, hidden=args.hidden, epochs=args.epochs, batch=args.batch,
                         lr=args.lr, val_frac=args.val_frac, device=device, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "hidden": args.hidden, "planet_dim": PLANET_DIM, "glob_dim": GLOB_DIM,
                **metrics}, args.out)
    print(f"[win_value] saved -> {args.out}  (val_AUC={metrics['val_auc']:.3f})", flush=True)


if __name__ == "__main__":
    main()
