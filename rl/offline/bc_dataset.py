"""BC action-recovery probe: can descriptive (source,target) edge features
recover which target a strong agent fired at?

Row = one (source, target) candidate with descriptive features (ETA, capture
cost, target econ/inbound, positioning, owner, global context) -- NO Tier-4
verdicts (score/roi/posture) so the probe stays honest. Label `fired=1` for the
(source, recovered-target) pairs in the logged action (target recovered via
`invert.first_hit_planet`); non-fired candidates from the same source/turn are
negatives.

Metric: top-1 target recovery (per source/turn, is the fired target ranked #1?)
+ logloss. Well-above-chance recovery from descriptive-only features confirms the
action schema + features carry the BC signal before any transformer net.
"""
import functools
import math
import random

from . import episodes, featbuild, invert, phase
from .. import config

_BC_FEATURE_VERSION = "bc-feats-1"
from ..geometry import crosses_sun, intercept_travel_turns
from ..masks import capture_need
from ..state import GameState
from ..tactical import TacticalView

_LOG_REF = math.log(config.SHIPS_LOG_REF)


def _ships_log(x):
    return math.log1p(max(0.0, x)) / _LOG_REF


def _edge_features(gs, view, src, tgt):
    """Descriptive (source,target) candidate features, family-prefixed."""
    send_ref = max(1, int(src.ships))
    eta = intercept_travel_turns(
        send_ref, src.x, src.y, tgt.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
    )
    need = capture_need(gs, src, tgt)
    avail = int(src.ships)
    gap, g_eta = view.future_gap.get(tgt.id, (0.0, 0)) if tgt.owner == gs.player else (0.0, 0)
    return {
        "eta__norm": min(eta, 50) / 50.0,
        "cost__capture_need_log": _ships_log(need),
        "cost__capturable_now": 1.0 if avail >= need else 0.0,
        "cost__avail_minus_need_log": _ships_log(max(0.0, avail - need)),
        "target__ships_log": _ships_log(tgt.ships),
        "target__prod_norm": tgt.production / config.PROD_MAX,
        "target__security": view.target_security.get(tgt.id, 0.0),
        "inbound__enemy_log": _ships_log(view.inbound_enemy.get(tgt.id, 0)),
        "inbound__friendly_log": _ships_log(view.inbound_friendly.get(tgt.id, 0)),
        "inbound__future_gap_log": _ships_log(max(0.0, gap)),
        "inbound__future_gap_eta": (min(g_eta, 50) / 50.0) if gap > 0 else 0.0,
        "pos__distance_norm": math.hypot(src.x - tgt.x, src.y - tgt.y) / config.CORNER_DIST,
        "pos__crosses_sun": 1.0 if crosses_sun(src.x, src.y, tgt.x, tgt.y) else 0.0,
        "pos__src_security": view.security.get(src.id, 0.0),
        "pos__src_ships_log": _ships_log(src.ships),
        "owner__is_mine": 1.0 if tgt.owner == gs.player else 0.0,
        "owner__is_neutral": 1.0 if tgt.owner == -1 else 0.0,
        "owner__is_enemy": 1.0 if tgt.owner not in (gs.player, -1) else 0.0,
        "global__turn_norm": gs.turn / config.TOTAL_TURNS,
        "global__ship_share": gs.my_total / (sum(gs.owner_strength.values()) or 1),
        "global__prod_share": gs.my_prod / (sum(gs.owner_production.values()) or 1),
    }


def _featurize_bc_episode(path, agent_filter, n_neg, seed):
    """Per-episode BC candidate featurizer (module-level so the process pool can
    pickle it; bind params via functools.partial).

    Negatives are seeded per-episode (`Random(f"{seed}:{episode_id}")`) so each
    replay is sampled independently and order-invariantly -- adding replays no
    longer reshuffles existing ones, which is what makes per-episode caching
    correct."""
    import pandas as pd

    rng = None
    rows = []
    for rec in episodes.iter_file_records(path, agent_filter=agent_filter,
                                          drop_draws=False, actions_only=True):
        if rng is None:
            rng = random.Random(f"{seed}:{rec['episode_id']}")
        gs = GameState(rec["obs"])
        # recover fired targets per source
        fired = {}
        for mv in rec["action"] or []:
            if not mv or len(mv) < 3:
                continue
            from_id = int(mv[0])
            src = gs.planet_by_id.get(from_id)
            if src is None or src.owner != gs.player:
                continue
            pid = invert.first_hit_planet(gs, from_id, float(mv[1]), int(mv[2]))
            if pid is None or pid in gs.comet_planet_ids or pid == from_id:
                continue
            fired.setdefault(from_id, set()).add(pid)
        if not fired:
            continue

        view = TacticalView.from_gamestate(gs)
        ph = phase.game_phase(gs)
        weight = rec["weight"]
        candidate_pool = [p.id for p in gs.planets if p.id not in gs.comet_planet_ids]

        for from_id, tgt_ids in fired.items():
            src = gs.planet_by_id[from_id]
            group = f"{rec['episode_id']}:{rec['turn']}:{from_id}"
            # positives
            for tid in tgt_ids:
                tgt = gs.planet_by_id.get(tid)
                if tgt is None:
                    continue
                row = _edge_features(gs, view, src, tgt)
                row.update(label=1, group=group, phase=ph, turn=rec["turn"],
                           episode=rec["episode_id"], weight=weight)
                rows.append(row)
            # negatives: sampled non-fired reachable targets
            negs = [pid for pid in candidate_pool if pid != from_id and pid not in tgt_ids]
            rng.shuffle(negs)
            for tid in negs[:n_neg]:
                tgt = gs.planet_by_id.get(tid)
                if tgt is None:
                    continue
                row = _edge_features(gs, view, src, tgt)
                row.update(label=0, group=group, phase=ph, turn=rec["turn"],
                           episode=rec["episode_id"], weight=weight)
                rows.append(row)

    return pd.DataFrame(rows)


def build_dataset(folder, agent_filter=None, n_neg=6, seed=0, use_cache=True,
                  max_workers=4):
    """DataFrame of candidate rows: edge features + label/group/phase/turn.

    `group` = f"{episode}:{turn}:{source_id}" -- the set of candidates competing
    for one source's launch (the unit for top-1 recovery). Negatives are sampled
    non-fired planets reachable from that source. Comet targets are dropped.

    Cached one parquet per episode keyed by (feature version, agent_filter,
    n_neg, seed, file content); only new/changed replays are featurized, in a
    process pool on the first build."""
    signature = f"{_BC_FEATURE_VERSION}|{agent_filter}|{n_neg}|{seed}"
    featurize = functools.partial(
        _featurize_bc_episode, agent_filter=agent_filter, n_neg=n_neg, seed=seed,
    )
    return featbuild.build_dataset(
        folder, signature=signature, featurize_path=featurize, subdir="bc",
        max_workers=max_workers, use_cache=use_cache,
    )


_PHASES = phase.PHASES + ("all",)


def _feature_cols(df):
    meta = {"label", "group", "phase", "turn", "episode", "weight"}
    return [c for c in df.columns if c not in meta]


def _top1_recovery(df, pred_col, by_phase=True, seed=0, weight_col=None):
    """Per group, fraction where the top-scored candidate is a fired target.
    Returns dict phase->{recovery, chance, n_groups}.

    Ties are broken randomly (seeded): rows are stored positives-first, so a
    constant-within-group predictor would otherwise pick the positive and report
    a spurious 100% -- jitter makes such a predictor score at chance. With
    `weight_col`, the average is weighted by each group's game decisiveness."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {}
    phases = (list(_PHASES) if by_phase else ["all"])
    for ph in phases:
        sub = df if ph == "all" else df[df["phase"] == ph]
        hits = chance = wsum = 0.0
        n_groups = 0
        for _g, grp in sub.groupby("group"):
            if grp["label"].sum() == 0 or len(grp) < 2:
                continue
            n_groups += 1
            w = float(grp[weight_col].iloc[0]) if weight_col else 1.0
            wsum += w
            scores = grp[pred_col].to_numpy() + rng.uniform(-1e-9, 1e-9, len(grp))
            top = grp.iloc[int(scores.argmax())]
            hits += w * int(top["label"] == 1)
            chance += w * (grp["label"].sum() / len(grp))
        out[ph] = {
            "recovery": hits / wsum if wsum else float("nan"),
            "chance": chance / wsum if wsum else float("nan"),
            "n_groups": n_groups,
        }
    return out


def fit(folder, agent_filter="auto", n_neg=6, test_frac=0.3, seed=0, verbose=True,
        exclude=()):
    """Train the descriptive-only BC probe; report top-1 recovery + logloss.
    Returns (classifier, feature_cols, report)."""
    import lightgbm as lgb
    from sklearn.metrics import log_loss
    from sklearn.model_selection import GroupShuffleSplit

    from . import teachers

    if agent_filter == "auto":
        # require >=2 games so the teacher's episodes can be group-split
        agent_filter = teachers.best_teacher(folder, min_games=2, exclude=exclude)

    df = build_dataset(folder, agent_filter=agent_filter, n_neg=n_neg, seed=seed)
    cols = _feature_cols(df)

    # split by episode so a game's candidates don't straddle train/test
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr, te = next(gss.split(df, df["label"], df["episode"]))
    df_train, df_test = df.iloc[tr].copy(), df.iloc[te].copy()

    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=seed, n_jobs=-1, verbosity=-1,
    )
    clf.fit(df_train[cols], df_train["label"], sample_weight=df_train["weight"])

    df_test["_pred"] = clf.predict_proba(df_test[cols])[:, 1]
    rec = _top1_recovery(df_test, "_pred")
    ll = log_loss(df_test["label"], df_test["_pred"].clip(1e-6, 1 - 1e-6), labels=[0, 1]) \
        if len(set(df_test["label"])) >= 2 else float("nan")

    report = {"teacher": agent_filter, "logloss": ll, "recovery": rec,
              "n_train": len(df_train), "n_test": len(df_test)}
    if verbose:
        _print_report(df, report)
    return clf, cols, report


def _print_report(df, report):
    print(f"\n=== BC action-recovery probe (descriptive only) ===")
    print(f"teacher={report['teacher']}  rows={len(df)}  "
          f"train={report['n_train']} test={report['n_test']}  logloss={report['logloss']:.3f}")
    print(f"{'phase':8} {'groups':>7} {'top1':>7} {'chance':>7}")
    for ph in _PHASES:
        r = report["recovery"][ph]
        print(f"{ph:8} {r['n_groups']:>7} {r['recovery']:>7.1%} {r['chance']:>7.1%}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="BC action-recovery probe")
    ap.add_argument("folder")
    ap.add_argument("--agent", default="auto", help="TeamName, 'auto', or 'all'")
    ap.add_argument("--n-neg", type=int, default=6)
    ap.add_argument("--exclude", nargs="*", default=[], help="teacher names to exclude")
    args = ap.parse_args()
    af = None if args.agent == "all" else args.agent
    fit(args.folder, agent_filter=af, n_neg=args.n_neg, exclude=args.exclude)
