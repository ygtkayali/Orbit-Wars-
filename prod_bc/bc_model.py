"""Per-planet BC policy (fresh, compact — not the archive autoregressive stack).

A shared DeepSets board encoder produces a context vector + a per-planet
embedding; three independent heads decode each OWNED planet on its own:

  - launch:  Bernoulli — does this planet launch this turn?
  - target:  categorical over planets (any reachable: ally relay / neutral /
             enemy), conditioned on the source via its edge-feature row.
  - amount:  categorical over fraction buckets (AMOUNT_FRACS).

No autoregressive conditioning between launches (the move-memorization concern):
coordination is carried only through the shared board context. Engine-legal by
construction — targets are masked to reachable planets at decode time.
"""
from __future__ import annotations

import os
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "archive") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "archive"))
from rl import contract                               # noqa: E402

N_FRACS = 4   # == len(bc_extract.AMOUNT_FRACS)


def _mlp(d_in, d_out, hidden):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out))


class PerPlanetBC(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        Dp, Df, Dg, De = contract.DP, contract.DF, contract.DG, contract.DE
        H = hidden
        self.planet_enc = _mlp(Dp, H, H)
        self.fleet_enc = _mlp(Df, H, H)
        self.glob_enc = nn.Sequential(nn.Linear(Dg, H), nn.ReLU())
        self.ctx_mlp = _mlp(3 * H, H, H)
        self.planet_emb = _mlp(2 * H, H, H)            # planet_enc ++ ctx
        self.launch_head = nn.Linear(H, 1)
        self.target_mlp = _mlp(2 * H + De, 1, H)       # tgt_emb ++ ctx ++ edge[src,tgt]
        self.amount_mlp = _mlp(3 * H + De, N_FRACS, H)  # src_emb ++ tgt_emb ++ ctx ++ edge

    # -- encoder ---------------------------------------------------------------
    def encode(self, planets, planet_mask, fleets, fleet_mask, glob):
        """planets [B,P,Dp], fleets [B,F,Df], glob [B,Dg] ->
        (planet_emb [B,P,H], ctx [B,H])."""
        pm = planet_mask.unsqueeze(-1).float()
        fm = fleet_mask.unsqueeze(-1).float()
        ph = self.planet_enc(planets) * pm
        fh = self.fleet_enc(fleets) * fm
        p_pool = ph.sum(1) / pm.sum(1).clamp(min=1.0)
        f_pool = fh.sum(1) / fm.sum(1).clamp(min=1.0)
        ctx = self.ctx_mlp(torch.cat([p_pool, f_pool, self.glob_enc(glob)], dim=-1))
        emb = self.planet_emb(torch.cat([ph, ctx.unsqueeze(1).expand_as(ph)], dim=-1))
        return emb, ctx

    # -- heads (B==1 convenience; trainer batches per example) -----------------
    def launch_logits(self, emb):
        return self.launch_head(emb).squeeze(-1)        # [B,P]

    def target_logits(self, emb, ctx, edges, src_row):
        """Logits over targets for one source row. emb [P,H], ctx [H],
        edges [P,P,De]. Returns [P]."""
        P = emb.shape[0]
        edge_row = edges[src_row]                       # [P,De]
        ctx_e = ctx.unsqueeze(0).expand(P, -1)
        return self.target_mlp(torch.cat([emb, ctx_e, edge_row], dim=-1)).squeeze(-1)

    def amount_logits(self, emb, ctx, edges, src_row, tgt_row):
        feat = torch.cat([emb[src_row], emb[tgt_row], ctx, edges[src_row, tgt_row]])
        return self.amount_mlp(feat)                    # [N_FRACS]
