"""Kaggle-style wrapper for a trained RL league checkpoint.

Usage:
    LEAGUE_CKPT=rl/checkpoints/league.pt python view_game.py --p0 league_agent.py --p1 old_top_agent.py
    LEAGUE_CKPT=rl/checkpoints/league.pt python test_agent.py --agent league_agent.py --baseline old_top_agent.py

Optional env:
    LEAGUE_DEVICE=cpu
    LEAGUE_MAX_LAUNCHES=5
"""
import os

import torch

from rl import config
from rl import policy as npol
from rl.action import compile_action
from rl.env import PlayerObs
from rl.featurize import featurize
from rl.model import ActorCritic, _actor_flags
from rl.pending import PendingFleets
from rl.state import GameState
from rl.tactical import TacticalView


CKPT_PATH = os.environ.get("LEAGUE_CKPT", "rl/checkpoints/league_target_inbound.pt")
DEVICE = os.environ.get("LEAGUE_DEVICE", "cpu")
MAX_LAUNCHES = int(os.environ.get("LEAGUE_MAX_LAUNCHES", config.K_MAX_LAUNCHES))

_model = None
_pending = PendingFleets()


def _load_model():
    global _model
    if _model is None:
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model = ActorCritic(**_actor_flags(ckpt)).to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _model = model
    return _model


def agent(obs):
    with torch.no_grad():
        model = _load_model()
        gs = GameState(obs)
        view = TacticalView.from_gamestate(gs)
        _pending.refresh(gs, view)
        tensors = featurize(gs, view)
        po = PlayerObs(gs.player, gs, view, tensors)
        action = npol.act(
            po, model, device=DEVICE, greedy=False, collect=False,
            max_launches=MAX_LAUNCHES)
        return compile_action(gs, tensors, action, _pending, masker=po.masker())
