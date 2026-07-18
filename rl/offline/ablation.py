"""Feature-family importance on Phi_win and the BC probe -> the Phase-1 obs list.

For each feature family: leave-one-group-out (drop, refit, delta), leave-one-
group-in (train on that family alone), and family-block permutation importance on
the full model. Reported by phase, because importance shifts and late-game P(win)
is trivially easy -- the value is the early/mid numbers (printed separately).

Expensive-family check: confirm the O(P*F*60) families (inbound, threat,
future_gap) earn their throughput cost; cheap-importance families are drop/approx
candidates for the RL obs list.
"""
import numpy as np

from . import aggregate, bc_dataset, fit_pwin, phase

_PHASES = phase.PHASES + ("all",)


def _family_of(col):
    return aggregate.family_of(col)


def _families(cols):
    seen = []
    for c in cols:
        fam = _family_of(c)
        if fam not in seen:
            seen.append(fam)
    return seen


def _train(df_train, cols, label, seed):
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=seed, n_jobs=-1, verbosity=-1,
    )
    clf.fit(df_train[cols], df_train[label])
    return clf


def _split(df, group_col, test_frac, seed):
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr, te = next(gss.split(df, df[df.columns[0]], df[group_col]))
    return df.iloc[tr].copy(), df.iloc[te].copy()


def _auc_eval(label):
    """Build a {phase: AUC} evaluator for a fitted clf."""
    def ev(clf, df_test, cols):
        p = clf.predict_proba(df_test[cols])[:, 1]
        out = {}
        for ph in _PHASES:
            m = slice(None) if ph == "all" else (df_test["phase"] == ph).values
            y = df_test[label].values[m]
            out[ph] = fit_pwin._safe_auc(y, p[m])
        return out
    return ev


def _bc_eval(clf, df_test, cols):
    """{phase: top-1 target recovery} for the BC dataset."""
    df = df_test.copy()
    df["_pred"] = clf.predict_proba(df[cols])[:, 1]
    rec = bc_dataset._top1_recovery(df, "_pred")
    return {ph: rec[ph]["recovery"] for ph in _PHASES}


def _permute_family(clf, df_test, cols, families, evaluate, seed):
    """Family-block permutation: shuffle all of a family's columns jointly,
    measure the drop in the 'all' score. Higher drop = more important."""
    rng = np.random.default_rng(seed)
    base = evaluate(clf, df_test, cols)["all"]
    out = {}
    for fam in families:
        fam_cols = [c for c in cols if _family_of(c) == fam]
        perm = df_test.copy()
        idx = rng.permutation(len(perm))
        for c in fam_cols:
            perm[c] = perm[c].values[idx]
        out[fam] = base - evaluate(clf, perm, cols)["all"]
    return out


def run_ablation(df, label, group_col, evaluate, test_frac=0.3, seed=0):
    cols = [c for c in df.columns
            if c not in {label, group_col, "phase", "turn", "episode", "group", "weight"}]
    families = _families(cols)
    df_train, df_test = _split(df, group_col, test_frac, seed)

    full = _train(df_train, cols, label, seed)
    base = evaluate(full, df_test, cols)

    logo, logi = {}, {}
    for fam in families:
        keep = [c for c in cols if _family_of(c) != fam]
        if keep:
            clf = _train(df_train, keep, label, seed)
            sc = evaluate(clf, df_test, keep)
            logo[fam] = {ph: base[ph] - sc[ph] for ph in _PHASES}  # drop when removed
        only = [c for c in cols if _family_of(c) == fam]
        clf = _train(df_train, only, label, seed)
        logi[fam] = evaluate(clf, df_test, only)

    perm = _permute_family(full, df_test, cols, families, evaluate, seed)
    return {"base": base, "logo": logo, "logi": logi, "perm": perm,
            "families": families}


def _print(title, res, higher_better=True):
    print(f"\n=== {title} ===")
    b = res["base"]
    print("full model score:  " + "  ".join(
        f"{ph}={b[ph]:.3f}" for ph in _PHASES if not np.isnan(b[ph])))
    print(f"\n{'family':16} {'LOGO drop(all)':>15} {'LOGI(all)':>10} {'perm(all)':>10}")
    # rank by LOGO drop @ all (importance)
    fams = sorted(res["families"],
                  key=lambda f: (res["logo"].get(f, {}).get("all", 0.0)), reverse=True)
    for f in fams:
        lo = res["logo"].get(f, {}).get("all", float("nan"))
        li = res["logi"].get(f, {}).get("all", float("nan"))
        print(f"{f:16} {lo:>+15.3f} {li:>10.3f} {res['perm'][f]:>+10.3f}")
    print("LOGO drop > 0 => family helps; LOGI = family-alone score; "
          "perm = score drop when family shuffled")


def main(folder, seed=0, exclude=()):
    from . import teachers

    # --- Phi_win (P(win|s)) ablation ---------------------------------------
    df_pwin = fit_pwin.build_dataset(folder)
    res_pwin = run_ablation(df_pwin, label="y", group_col="group",
                            evaluate=_auc_eval("y"), seed=seed)
    _print("Phi_win feature-family importance (metric = AUC)", res_pwin)

    # --- BC action-recovery ablation ---------------------------------------
    teacher = teachers.best_teacher(folder, min_games=2, exclude=exclude)
    df_bc = bc_dataset.build_dataset(folder, agent_filter=teacher, seed=seed)
    res_bc = run_ablation(df_bc, label="label", group_col="episode",
                          evaluate=_bc_eval, seed=seed)
    _print(f"BC action-recovery importance (metric = top-1, teacher={teacher})", res_bc)
    return res_pwin, res_bc


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Feature-family ablation")
    ap.add_argument("folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    main(args.folder, seed=args.seed, exclude=args.exclude)
