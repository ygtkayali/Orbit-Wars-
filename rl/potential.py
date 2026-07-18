"""Reward potential Phi and potential-based shaping (Phase 0 contract).

Phi(s) in [-1, 1], centered so Phi(terminal) ~= terminal reward. Shaped reward
is the potential-based form  r = r_env + (gamma * Phi(s') - Phi(s))  which is
policy-invariant for ANY Phi (Ng et al.) -- it densifies credit without
changing the optimal policy.

Phase 0 ships Phi0 (analytic, projected-final-ship share). Phi_win (a learned
calibrated P(win|s)) is the parallel track delivered by the offline harness; a
loader hook is provided but not required for Phase 1.
"""
from . import config


def _projected_strength(gs):
    """Win metric extrapolated: per owner, ships + production*turns_remaining
    over owned planets, plus in-flight fleet ships. Returns dict owner->float.

    Neutral planets (owner -1) do not produce in the engine, so they are
    excluded -- consistent with how the engine scores at turn 500.
    """
    turns_remaining = max(0, config.TOTAL_TURNS - gs.turn)
    proj = {}
    for p in gs.planets:
        if p.owner == -1 or p.id in gs.comet_planet_ids:
            continue
        proj[p.owner] = proj.get(p.owner, 0.0) + p.ships + p.production * turns_remaining
    for f in gs.fleets:
        if f.owner == -1:
            continue
        proj[f.owner] = proj.get(f.owner, 0.0) + f.ships
    return proj


def phi0(gs):
    """Analytic potential: 2 * my_share_of_projected_strength - 1, in [-1, 1].

    my_share = proj_me / sum(proj_all). Returns 0.0 when no strength exists.
    """
    proj = _projected_strength(gs)
    total = sum(proj.values())
    if total <= 0:
        return 0.0
    mine = proj.get(gs.player, 0.0)
    return 2.0 * (mine / total) - 1.0


class Potential:
    """Callable potential. Defaults to phi0; can wrap a learned Phi_win later.

    A learned model is expected to expose `predict_win_prob(gs) -> p in [0,1]`;
    we center it to [-1, 1] as Phi = 2*p - 1 to match the terminal scale.
    """

    def __init__(self, win_model=None):
        self.win_model = win_model

    def __call__(self, gs):
        if self.win_model is None:
            return phi0(gs)
        p = float(self.win_model.predict_win_prob(gs))
        return 2.0 * p - 1.0


def shaped_reward(phi_prev, phi_cur, terminal_reward=0.0, gamma=config.GAMMA):
    """r_t = r_env + (gamma * Phi(s') - Phi(s)).

    Pass terminal_reward (+1/-1/0) only on the terminal transition; it is the
    dominant unbiased anchor. The potential difference is the dense shaping.
    """
    return terminal_reward + (gamma * phi_cur - phi_prev)
