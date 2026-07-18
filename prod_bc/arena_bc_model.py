"""Per-planet BC policy for the LEAN arena feature set.

Shared DeepSets board encoder + per-planet heads, re-dimmed to the arena
features in `arena_features` (DP/DF/DG/DE), with BATCHED head helpers so the
trainer scores every owned planet in a minibatch at once.

The launch decision is FOLDED INTO the target head: each owned planet picks from
a single categorical over {HOLD} ++ {targets}. There is no separate launch head,
no launch threshold (tau), and no capture gate — sampling this categorical
reproduces the strong-player hold/launch rate directly (HOLD == row 0). The
amount head is conditioned on (source, chosen target) and only used when the
planet does not HOLD. Engine-legal by construction: targets are masked to alive
planets at decode.
"""
from __future__ import annotations

import torch
from torch import nn

from prod_bc.arena_features import DP, DF, DG, DE

N_FRACS = 4   # == len(arena_extract.AMOUNT_FRACS)


def _mlp(d_in, d_out, hidden):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out))


class ArenaPerPlanetBC(nn.Module):
    """Per-planet BC. `arch` selects the board encoder; both return the same
    (emb [B,P,H], ctx [B,H]) contract, so the heads are arch-agnostic.

      - "deepset": mean-pooled DeepSets context (cheap, relational only via the
        shared context vector).
      - "attn": edge-biased self-attention over a [global ++ planet] token
        sequence — each planet attends to every other along the edge features
        (reachability / capture-need), capturing pairwise board structure the
        mean-pool averages away.
      - "relational": the deepset spine PLUS one edge-conditioned message layer
        in deepset's own idiom (sum/mean+max aggregation, NO softmax). For each
        planet i it pools edge-gated messages MLP(ph[j] ++ edge[i,j]) over the
        other planets j, so i sees "j's strength scaled by my reach/capture-need
        toward j" — the pairwise signal mean-pool averages away and attention
        only fed to its weights, not its messages. The message head is near-zero
        initialized, so the model STARTS identical to deepset and only learns
        relational structure if it pays (graceful, low-variance, data-efficient).
    """

    def __init__(self, hidden: int = 128, arch: str = "deepset",
                 n_layers: int = 2, n_heads: int = 4, de: int = DE,
                 hm: int = 64):
        super().__init__()
        H = hidden
        self.arch = arch
        self.n_heads = n_heads
        self.de = de
        self.hm = hm
        self.planet_enc = _mlp(DP, H, H)
        self.fleet_enc = _mlp(DF, H, H)
        self.glob_enc = nn.Sequential(nn.Linear(DG, H), nn.ReLU())
        # DeepSets-only context modules. Context pools planets+fleets with BOTH
        # mean and max (5*H: p_mean ++ p_max ++ f_mean ++ f_max ++ glob): mean is
        # the board average, max keeps the extremes mean averages away (the one
        # huge enemy stack / the single most-capturable planet) that drive
        # decisions. Cheap, and the canonical DeepSets upgrade over mean-only.
        self.ctx_mlp = _mlp(5 * H, H, H)
        # planet_emb input: ph ++ ctx (++ relational mean+max for the "relational"
        # arch, which appends 2*hm to each planet embedding).
        self.planet_emb = _mlp(2 * H + (2 * hm if arch == "relational" else 0), H, H)
        # attention-only modules
        if arch == "attn":
            self.edge_bias = nn.Linear(de, n_heads)     # edges -> per-head attn bias
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(H, n_heads, dim_feedforward=2 * H,
                                           batch_first=True, norm_first=True)
                for _ in range(n_layers)])
        # relational-only module: edge-conditioned message MLP (ph[j] ++ edge[i,j])
        # -> Hm. Hidden width == hm so hm is a real compute/memory knob. Last layer
        # zero-init so messages start at 0 (== deepset) until training moves them.
        if arch == "relational":
            self.msg_mlp = _mlp(H + de, hm, hm)
            nn.init.zeros_(self.msg_mlp[-1].weight)
            nn.init.zeros_(self.msg_mlp[-1].bias)
        self.hold_mlp = _mlp(2 * H, 1, H)               # src_emb ++ ctx -> HOLD logit
        self.target_mlp = _mlp(2 * H + de, 1, H)        # tgt_emb ++ ctx ++ edge[src,tgt]
        self.amount_mlp = _mlp(3 * H + de, N_FRACS, H)  # src_emb ++ tgt_emb ++ ctx ++ edge

    # -- encoder --------------------------------------------------------------
    def encode(self, planets, planet_mask, fleets, fleet_mask, glob, edges=None):
        """planets [B,P,DP], fleets [B,F,DF], glob [B,DG], edges [B,P,P,DE] ->
        emb [B,P,H], ctx [B,H]. `edges` is used only by the "attn" arch (edge
        attention bias); the DeepSets arch ignores it."""
        if self.arch == "attn":
            return self._encode_attn(planets, planet_mask, fleets, fleet_mask, glob, edges)
        if self.arch == "relational":
            return self._encode_relational(planets, planet_mask, fleets, fleet_mask, glob, edges)
        return self._encode_deepset(planets, planet_mask, fleets, fleet_mask, glob)

    @staticmethod
    def _mean_max(h_raw, mask):
        """Masked (mean, max) pool over the set dim. Masked rows are excluded
        from both; an empty set (no valid rows, e.g. no fleets in flight) pools
        to 0 so the context stays finite."""
        m = mask.unsqueeze(-1).float()
        mean = (h_raw * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = h_raw.masked_fill(m == 0, float("-inf")).max(1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        return mean, mx

    def _encode_deepset(self, planets, planet_mask, fleets, fleet_mask, glob):
        ph_raw = self.planet_enc(planets)
        fh_raw = self.fleet_enc(fleets)
        p_mean, p_max = self._mean_max(ph_raw, planet_mask)
        f_mean, f_max = self._mean_max(fh_raw, fleet_mask)
        ctx = self.ctx_mlp(torch.cat([p_mean, p_max, f_mean, f_max,
                                      self.glob_enc(glob)], dim=-1))
        ph = ph_raw * planet_mask.unsqueeze(-1).float()
        emb = self.planet_emb(torch.cat([ph, ctx.unsqueeze(1).expand_as(ph)], dim=-1))
        return emb, ctx

    def _encode_relational(self, planets, planet_mask, fleets, fleet_mask, glob, edges):
        """DeepSets context + one edge-conditioned message pass. edges[b,i,j] is
        the i->j edge (reach / capture-need toward j), so for planet i the message
        from j carries j's encoded features gated by i's relation to j."""
        ph_raw = self.planet_enc(planets)                # [B,P,H]
        fh_raw = self.fleet_enc(fleets)
        p_mean, p_max = self._mean_max(ph_raw, planet_mask)
        f_mean, f_max = self._mean_max(fh_raw, fleet_mask)
        ctx = self.ctx_mlp(torch.cat([p_mean, p_max, f_mean, f_max,
                                      self.glob_enc(glob)], dim=-1))
        B, P, H = ph_raw.shape
        # message[b,i,j] = MLP(ph[j] ++ edge[i,j]) — source j broadcast over the i
        # axis, edges already laid out [b,i,j,DE].
        ph_j = ph_raw.unsqueeze(1).expand(B, P, P, H)    # [B,i,j,H]
        msg = self.msg_mlp(torch.cat([ph_j, edges], dim=-1))   # [B,i,j,Hm]
        # aggregate over neighbours j: alive and j != i, with mean+max.
        eye = torch.eye(P, dtype=torch.bool, device=planets.device)
        jm = planet_mask.unsqueeze(1).expand(B, P, P) & ~eye.unsqueeze(0)  # [B,i,j]
        m = jm.unsqueeze(-1).float()
        rel_mean = (msg * m).sum(2) / m.sum(2).clamp(min=1.0)              # [B,P,Hm]
        rel_max = msg.masked_fill(m == 0, float("-inf")).max(2).values
        rel_max = torch.where(torch.isfinite(rel_max), rel_max, torch.zeros_like(rel_max))
        ph = ph_raw * planet_mask.unsqueeze(-1).float()
        emb = self.planet_emb(torch.cat([ph, ctx.unsqueeze(1).expand_as(ph),
                                         rel_mean, rel_max], dim=-1))
        return emb, ctx

    def _encode_attn(self, planets, planet_mask, fleets, fleet_mask, glob, edges=None):
        B, P, _ = planets.shape
        H = self.planet_enc[-1].out_features
        nh = self.n_heads
        # Fleets are NOT tokens in the attention sequence (only [global ++ planets]),
        # so the global token is their only path in: seed it with fleet mean+max.
        f_mean, f_max = self._mean_max(self.fleet_enc(fleets), fleet_mask)
        g = self.glob_enc(glob) + f_mean + f_max         # [B,H] global token init
        ph = self.planet_enc(planets)                    # [B,P,H]
        x = torch.cat([g.unsqueeze(1), ph], dim=1)       # [B,1+P,H]
        T = P + 1
        # additive attention bias [B*nh, T, T]; planet x planet block from edges
        bias = x.new_zeros(B, nh, T, T)
        if edges is not None:
            bias[:, :, 1:, 1:] = self.edge_bias(edges).permute(0, 3, 1, 2)
        # fold key padding into the additive float mask (-inf on dead-planet key
        # columns) so src_mask is a single float tensor — avoids the torch
        # float/bool mask-mismatch deprecation. Global token is always valid, so
        # no query row is fully masked (no NaN).
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device),
                           planet_mask], dim=1)           # [B,T]
        bias = bias.masked_fill(~valid.view(B, 1, 1, T), float("-inf"))
        attn_mask = bias.reshape(B * nh, T, T)
        for layer in self.layers:
            x = layer(x, src_mask=attn_mask)
        return x[:, 1:], x[:, 0]                          # emb [B,P,H], ctx [B,H]

    def hold_logits_batched(self, emb, ctx, b_idx, src_rows):
        """HOLD logit for each owned source (b_idx[l], src_rows[l]): [L].
        Combined with target_logits_batched as the row-0 of the {HOLD|targets}
        categorical."""
        src_e = emb[b_idx, src_rows]                     # [L,H]
        ctx_b = ctx[b_idx]
        return self.hold_mlp(torch.cat([src_e, ctx_b], dim=-1)).squeeze(-1)

    # -- batched heads over a flat set of owned planets -----------------------
    def target_logits_batched(self, emb, ctx, edges, b_idx, src_rows):
        """For L launch points (b_idx[l], src_rows[l]) return logits over all P
        targets: [L,P]. Caller masks invalid targets."""
        P = emb.shape[1]
        emb_b = emb[b_idx]                               # [L,P,H]
        ctx_b = ctx[b_idx].unsqueeze(1).expand(-1, P, -1)
        edge_row = edges[b_idx, src_rows]                # [L,P,DE]
        return self.target_mlp(torch.cat([emb_b, ctx_b, edge_row], dim=-1)).squeeze(-1)

    def amount_logits_batched(self, emb, ctx, edges, b_idx, src_rows, tgt_rows):
        """[L,N_FRACS] for L launch points with chosen targets."""
        src_e = emb[b_idx, src_rows]                     # [L,H]
        tgt_e = emb[b_idx, tgt_rows]
        ctx_b = ctx[b_idx]
        edge = edges[b_idx, src_rows, tgt_rows]          # [L,DE]
        return self.amount_mlp(torch.cat([src_e, tgt_e, ctx_b, edge], dim=-1))
