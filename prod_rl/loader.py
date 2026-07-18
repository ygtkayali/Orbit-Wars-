"""Shared loaders: the production_high module (not a package — load by path)
and the kaggle ``make`` with the OpenSpiel import-noise guard."""
from __future__ import annotations

import importlib.util
import logging
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PRODHIGH_MODNAME = "prodhigh_main"


def load_production_high():
    """Load (once) production_high/main.py; it puts its own dir on sys.path
    for orbit_lite."""
    if _PRODHIGH_MODNAME in sys.modules:
        return sys.modules[_PRODHIGH_MODNAME]
    path = os.path.join(ROOT, "production_high", "main.py")
    spec = importlib.util.spec_from_file_location(_PRODHIGH_MODNAME, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_PRODHIGH_MODNAME] = mod
    spec.loader.exec_module(mod)
    return mod


def seat_observation(env, p: int):
    """Seat p's observation with missing per-step fields injected.

    CRITICAL: with manual ``env.step`` driving, the orbit_wars interpreter
    only maintains ``step`` on seat 0's observation — seats ≥ 1 never get the
    key (kaggle's own runner injects it per agent). Our adapter defaults a
    missing step to 0, which makes ``ProducerLiteRuntime.tensor_action`` treat
    EVERY turn as a new game and wipe its movement cache/objective state —
    silently lobotomizing any agent not in seat 0. Always read seat
    observations through this helper in manually-stepped games.
    """
    raw = env.state[p]["observation"]
    get = raw.get if hasattr(raw, "get") else lambda k, d=None: getattr(raw, k, d)
    if get("step") is not None:
        return raw
    fixed = dict(raw)
    obs0 = env.state[0]["observation"]
    get0 = obs0.get if hasattr(obs0, "get") else lambda k, d=None: getattr(obs0, k, d)
    fixed["step"] = int(get0("step", 0))
    return fixed


def import_kaggle_make():
    """kaggle_environments eagerly imports every bundled env; OpenSpiel spams
    INFO during that import. Same guard as archive/rl/env.py."""
    prev = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        from kaggle_environments import make
    finally:
        logging.disable(prev)
    return make
