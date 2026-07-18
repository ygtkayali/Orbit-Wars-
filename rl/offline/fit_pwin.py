"""Fit Phi_win = calibrated P(win | s): the credit-core shaping potential.

Pipeline: replay logs -> per-state aggregate features (cached to parquet) ->
group-split by episode -> LightGBM + isotonic calibration -> by-phase AUC/logloss
vs the Phi0 analytic baseline.

The fitted `WinModel.predict_win_prob(gs)` runs on a live GameState, so
`rl.potential.Potential(win_model=WinModel.load(path))` works unchanged.

NOTE: with only a handful of episodes the held-out metrics are noisy and the
gate (mid-game AUC > ~0.6, beats Phi0) is not meaningfully testable yet -- this
validates the pipeline end-to-end; real numbers come after dataset scale-up.
"""
import os
import warnings

import numpy as np

from . import aggregate, episodes, featbuild, phase
from ..state import GameState
from ..tactical import TacticalView

_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
_PHASES = phase.PHASES + ("all",)


def _resolve_folders(folders):
    import glob

    if isinstance(folders, (str, os.PathLike)):
        folders = [folders]
    out = []
    for item in folders:
        matches = glob.glob(os.fspath(item))
        out.extend(matches or [os.fspath(item)])
    resolved = sorted(dict.fromkeys(out))
    missing = [path for path in resolved if not os.path.isdir(path)]
    if missing:
        raise FileNotFoundError(f"episode folder(s) not found: {', '.join(missing)}")
    return resolved


def _featurize_pwin_episode(path):
    """Per-episode Phi_win featurizer (module-level so the process pool can
    pickle it). One row per non-draw (step, seat) state; holds included."""
    import pandas as pd

    rows = []
    for rec in episodes.iter_file_records(path, drop_draws=True, actions_only=False):
        if rec["y"] is None:
            continue
        gs = GameState(rec["obs"])
        view = TacticalView.from_gamestate(gs)
        feats = aggregate.position_features(gs, view)
        feats["y"] = float(rec["y"])
        feats["weight"] = float(rec["weight"])
        feats["group"] = rec["episode_id"]
        feats["turn"] = rec["turn"]
        feats["phase"] = phase.game_phase(gs)
        rows.append(feats)
    return pd.DataFrame(rows)


def build_dataset(folders, use_cache=True, max_workers=4):
    """Return a pandas DataFrame: feature columns + meta (y, group, phase, turn).

    Rows are every non-draw (step, seat) state (holds included -- Phi must value
    quiet turns). Cached one parquet per episode keyed by (feature version,
    file content); only new/changed replays are (re)featurized. This path is
    RNG-free, so the concatenated result is identical regardless of caching or
    parallelism."""
    import pandas as pd

    frames = []
    for folder in _resolve_folders(folders):
        df = featbuild.build_dataset(
            folder, signature=aggregate.FEATURE_VERSION,
            featurize_path=_featurize_pwin_episode, subdir="pwin",
            max_workers=max_workers, use_cache=use_cache,
        )
        if len(df):
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _feature_cols(df):
    meta = {"y", "weight", "group", "turn", "phase"}
    return [c for c in df.columns if c not in meta]


def _group_split(df, test_frac, seed):
    """Split by episode group. Returns (train_idx, test_idx)."""
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr, te = next(gss.split(df, df["y"], df["group"]))
    return df.index[tr], df.index[te]


class WinModel:
    """Wraps the LightGBM classifier + isotonic calibrator + feature order.

    `predict_win_prob(gs)` aggregates features from a live GameState and returns
    a calibrated probability in [0, 1] -- the form `rl.potential.Potential`
    expects."""

    def __init__(self, model, iso, columns):
        self.model = model
        self.iso = iso
        self.columns = list(columns)

    def _raw(self, X):
        # Inference predicts on a bare ndarray (fast path; the rollout hot loop
        # can't afford a per-call DataFrame), but the LGBM was fitted with named
        # columns -> sklearn emits a cosmetic "valid feature names" UserWarning.
        # Suppress it here, at the single shared predict site, so it's quiet under
        # every entrypoint and in the spawn-pool workers (not just model.main()).
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return self.model.predict_proba(np.asarray(X))[:, 1]

    def _calibrate(self, raw):
        return self.iso.predict(raw) if self.iso is not None else raw

    def predict_win_prob(self, gs):
        feats = aggregate.position_features(gs)
        vec = np.array([[feats[c] for c in self.columns]], dtype=np.float64)
        return float(self._calibrate(self._raw(vec))[0])

    def predict_batch(self, X):
        return self._calibrate(self._raw(X))

    def save(self, path):
        import joblib
        joblib.dump({"model": self.model, "iso": self.iso, "columns": self.columns}, path)

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        return cls(d["model"], d["iso"], d["columns"])


def _safe_auc(y, p, sample_weight=None):
    from sklearn.metrics import roc_auc_score
    if len(set(y)) < 2:
        return float("nan")
    return roc_auc_score(y, p, sample_weight=sample_weight)


def _safe_logloss(y, p, sample_weight=None):
    from sklearn.metrics import log_loss
    p = np.clip(p, 1e-6, 1 - 1e-6)
    if len(set(y)) < 2:
        return float("nan")
    return log_loss(y, p, labels=[0, 1], sample_weight=sample_weight)


def fit(folders, test_frac=0.25, calib_frac=0.25, seed=0, save_path=None,
        verbose=True):
    """Build data, train Phi_win, report by-phase metrics vs Phi0. Returns
    (WinModel, metrics_dict)."""
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    df = build_dataset(folders)
    cols = _feature_cols(df)

    train_idx, test_idx = _group_split(df, test_frac, seed)
    df_train, df_test = df.loc[train_idx], df.loc[test_idx]

    # carve a calibration split out of train (group-disjoint)
    n_train_groups = df_train["group"].nunique()
    if n_train_groups >= 2:
        fit_idx, calib_idx = _group_split(df_train, calib_frac, seed + 1)
        df_fit, df_calib = df_train.loc[fit_idx], df_train.loc[calib_idx]
    else:
        df_fit, df_calib = df_train, df_train  # too few groups to hold out

    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=seed, n_jobs=-1, verbosity=-1,
    )
    clf.fit(
        df_fit[cols], df_fit["y"], sample_weight=df_fit["weight"],
        eval_set=[(df_calib[cols], df_calib["y"])],
        eval_sample_weight=[df_calib["weight"]],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
    )

    # isotonic calibration on the calib split's raw scores
    raw_calib = clf.predict_proba(df_calib[cols])[:, 1]
    iso = None
    if len(set(df_calib["y"])) >= 2:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_calib, df_calib["y"], sample_weight=df_calib["weight"])

    win_model = WinModel(clf, iso, cols)

    # --- metrics by phase, model vs Phi0 baseline ---------------------------
    # Both unweighted and decisiveness-weighted AUC/logloss are reported; the
    # WEIGHTED held-out AUC is the gate (Phi should be sharp on decisive
    # positions, noisy on drags by construction).
    metrics = {"counts": {}, "model": {}, "phi0": {}}
    p_model = win_model.predict_batch(df_test[cols].values)
    p_phi0 = ((df_test["projected__phi0"].values + 1.0) / 2.0)
    for ph in _PHASES:
        m = (df_test["phase"] == ph).values if ph != "all" else slice(None)
        y = df_test["y"].values[m] if ph != "all" else df_test["y"].values
        w = df_test["weight"].values[m] if ph != "all" else df_test["weight"].values
        pm = p_model[m] if ph != "all" else p_model
        pp = p_phi0[m] if ph != "all" else p_phi0
        metrics["counts"][ph] = int(len(y))
        metrics["model"][ph] = {
            "auc": _safe_auc(y, pm), "auc_w": _safe_auc(y, pm, w),
            "logloss": _safe_logloss(y, pm),
        }
        metrics["phi0"][ph] = {
            "auc": _safe_auc(y, pp), "auc_w": _safe_auc(y, pp, w),
            "logloss": _safe_logloss(y, pp),
        }

    if save_path is None:
        save_path = os.path.join(_CACHE_DIR, "pwin_model.joblib")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    win_model.save(save_path)

    if verbose:
        _print_metrics(df, df_train, df_test, df_calib, metrics, save_path)
    return win_model, metrics


def _print_metrics(df, df_train, df_test, df_calib, metrics, save_path):
    print(f"\n=== Phi_win fit ===")
    print(f"rows={len(df)} groups={df['group'].nunique()}  "
          f"train={len(df_train)} test={len(df_test)} calib={len(df_calib)}")
    print(f"mean game weight={df['weight'].mean():.3f} "
          f"(min={df['weight'].min():.3f})")
    print(f"test groups: {sorted(df_test['group'].unique())}")
    print(f"\n{'phase':8} {'n':>5}  {'mdlAUCw':>8} {'phi0AUCw':>8}  "
          f"{'mdlAUC':>7} {'phi0AUC':>7}  {'mdlLL':>7} {'phi0LL':>7}")
    for ph in _PHASES:
        n = metrics["counts"][ph]
        mw, pw = metrics["model"][ph]["auc_w"], metrics["phi0"][ph]["auc_w"]
        ma, pa = metrics["model"][ph]["auc"], metrics["phi0"][ph]["auc"]
        mll, pll = metrics["model"][ph]["logloss"], metrics["phi0"][ph]["logloss"]
        print(f"{ph:8} {n:>5}  {mw:>8.3f} {pw:>8.3f}  {ma:>7.3f} {pa:>7.3f}  "
              f"{mll:>7.3f} {pll:>7.3f}")
    print(f"\nsaved -> {save_path}")
    print("gate: WEIGHTED held-out AUC in conflict phases > ~0.6 and beats phi0, "
          "calibrated -- not meaningfully testable at this episode count")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Fit Phi_win calibrated P(win|s)")
    ap.add_argument("folders", nargs="+", help="episode replay folder(s) or globs")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fit(args.folders, test_frac=args.test_frac, seed=args.seed)
