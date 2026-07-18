"""Batched per-planet decode driver for the full-NN policy (PPO spine).

The policy is `ArenaPerPlanetBC`: each owned planet emits its own engine-legal
move from a folded ``{HOLD | targets}`` categorical + a conditional amount head.
This driver runs that decode for ALL arena lanes at once (lane = game x seat) and
emits the engine's launch-tensor move dict, so a single `BatchedEngine.step` and
one `model.encode` advance the whole batch — the per-planet analog of the residual
stack's `BatchedResidualDriver`, but the policy proposes moves instead of
re-ranking the scripted planner's candidates.

It is the batched, kaggle-free twin of `prod_bc.arena_bc_harness.decode`:
 - same folded {HOLD|target} categorical (HOLD == row 0), same temperature /
   hold_bias knobs, same amount buckets, same reachable-target masking;
 - angles come from the arena planner's batched `_aim` (the engine-native twin of
   the kaggle `aim_angle` the harness borrows) instead of a kaggle GameState, and
   an unaimable / non-viable sampled target is dropped exactly as the harness
   drops an `aim_angle is None` launch.

Per turn it records, for every owned planet, the sampled choice + amount and their
log-probs (plus the masks and feature tensors needed to recompute them), so PPO
can differentiate the turn's composite action. The turn's joint log-prob is the
sum over owned planets of ``log P(choice) + [launched] log P(amount)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from prod_bc.arena_extract import AMOUNT_FRACS
from prod_bc.arena_features import bc_features

_REACH = 2          # edge channel index for `reachable` (== arena_features _edges)
_NEG = -1e9
M_CAP = 16          # engine max launches per seat per turn (engine.M_CAP)


@dataclass
class PPBatchedTurn:
    """One decision turn for the whole batch (sliced per-lane by the rollout).

    The flat owned-planet axis L spans every owned planet across all lanes:
    ``o_b[l]`` is the lane, ``o_src[l]`` the planet slot. All tensors are
    detached (collection is no-grad; PPO recomputes log-probs from `feats`)."""
    feats: dict                 # batched bc_features dict, detached (for recompute)
    o_b: torch.Tensor           # [L] lane index
    o_src: torch.Tensor         # [L] source planet slot
    reach: torch.Tensor         # [L,P] valid-target mask used for the categorical
    choice: torch.Tensor        # [L] 0 == HOLD, else target_slot + 1
    amount: torch.Tensor        # [L] amount bucket, -1 for HOLD rows
    choice_logp: torch.Tensor   # [L] log P(choice)
    amount_logp: torch.Tensor   # [L] log P(amount) (0 for HOLD rows)
    send_amt: torch.Tensor      # [L] absolute ships fired (0 for HOLD rows) -- diag only


def _within_lane_col(lane_l: torch.Tensor):
    """Column index of each launched row within its lane (0,1,2,... per lane).
    lane_l [L'] long -> col [L'] long, via a stable sort + first-occurrence offset."""
    if lane_l.numel() == 0:
        return lane_l.clone()
    sl, perm = torch.sort(lane_l, stable=True)
    within = torch.arange(sl.numel(), device=lane_l.device)
    first = torch.searchsorted(sl, sl)            # leftmost == first occurrence (sorted)
    col_sorted = within - first
    col = torch.empty_like(col_sorted)
    col[perm] = col_sorted
    return col


class BatchedPerPlanetDriver:
    """Drives `ArenaPerPlanetBC` over arena lanes; reuses a `BatchedPlanner` only
    for its engine-native aim (`_aim`) and launch-tensor packer (`_launch_tensors`).

    lane_models / lane_model_idx / lane_greedy support a league: every lane decodes
    with its routed model (learner / mirror / snapshot) at its own greedy flag. The
    learner (index 0) is the only one whose per-turn records are kept."""

    def __init__(self, model, planner, *, horizon, temperature=0.7, hold_bias=0.0,
                 greedy=False, generator=None, lane_models=None,
                 lane_model_idx=None, lane_greedy=None, record=True, separated=False,
                 fire_conf=0.0):
        self.model = model
        self.planner = planner
        self.horizon = horizon
        self.temperature = float(temperature)
        self.hold_bias = float(hold_bias)
        self.greedy = greedy
        # fire_conf (folded head only): suppress a launch whose CHOSEN-target
        # probability is below this threshold -> HOLD instead. Targets the "random
        # firing" layer (low-confidence launches on spread/OOD distributions) while
        # keeping confident relays/attacks. 0.0 = off. DECODE-TIME knob (eval/deploy).
        self.fire_conf = float(fire_conf)
        # separated head: decode fire/HOLD as an independent Bernoulli gate
        # (sigmoid(-hold)) + a target softmax, instead of the folded {HOLD|target}
        # categorical. Must match how the checkpoint was trained (ckpt['separated']).
        self.separated = separated
        self.generator = generator
        # record=False skips storing per-turn on-device feature/decision tensors —
        # used by eval / critic warm start (run to terminal, ≤500 turns) where the
        # policy records are unused and would otherwise pin GPU memory per turn.
        self.record = record
        self.lane_models = lane_models if lane_models is not None else [model]
        self.lane_model_idx = lane_model_idx   # [N] long or None (all learner)
        self.lane_greedy = lane_greedy         # [N] bool or None
        self.records: list[PPBatchedTurn] = []
        self.last_f: dict | None = None        # most recent batched bc_features (all lanes)

    # -- per-model decode over a subset of lanes -----------------------------
    def _decode_model(self, model, f, view, eng, pid, game_of, lane_sel, greedy, record):
        """Decode the lanes in `lane_sel` (bool [N]) with `model`. Returns the
        padded engine-launch fields for those lanes + (if `record`) a PPBatchedTurn."""
        device = f["planets"].device
        N, P = f["planets"].shape[0], f["planets"].shape[1]
        out = dict(src=torch.zeros(N, 0, dtype=torch.long, device=device),
                   tgt=torch.zeros(N, 0, dtype=torch.long, device=device),
                   send=torch.zeros(N, 0, device=device))
        # Encode ONLY this model's lanes. The encoder is per-lane independent
        # (pool / message / attention are all within-lane over P/F; the batch dim
        # never mixes), so encoding the lane_sel subset is bit-identical to
        # encoding all N lanes and slicing — but in the league this turns ~M
        # full-batch encodes (one per learner + snapshot model) into one batch's
        # worth total, which is the dominant league rollout cost.
        sidx = lane_sel.nonzero(as_tuple=True)[0]                    # [Ns] global lanes (ascending)
        pl_s = f["planets"][sidx]; pm_s = f["planet_mask"][sidx]
        ed_s = f["edges"][sidx]                                      # [Ns,P,P,DE]
        emb, ctx = model.encode(pl_s, pm_s, f["fleets"][sidx], f["fleet_mask"][sidx],
                                f["glob"][sidx], ed_s)
        own = (pl_s[:, :, 0] > 0.5) & pm_s                          # [Ns,P]
        o_b, o_src = own.nonzero(as_tuple=True)                      # [L] (o_b indexes the subset)
        L = o_b.numel()
        if L == 0:
            return out, None
        gb = sidx[o_b]                                               # [L] global lane per owner

        hold = model.hold_logits_batched(emb, ctx, o_b, o_src)       # [L]
        tl = model.target_logits_batched(emb, ctx, ed_s, o_b, o_src)  # [L,P]
        reach = (ed_s[:, :, :, _REACH] > 0.5)[o_b, o_src].clone()    # [L,P]
        reach[torch.arange(L, device=device), o_src] = False         # no self-target
        reach &= pm_s[o_b]
        tl = torch.where(reach, tl, torch.full_like(tl, _NEG))
        if self.separated:
            # SEPARATED decode: independent fire/HOLD gate P(fire)=sigmoid(-(hold+bias)),
            # gated to planets that have a reachable target, then target ~ softmax(tl).
            fire_logit = -(hold + self.hold_bias)                    # [L]
            has_tgt = reach.any(dim=1)
            tlogp = torch.log_softmax(tl / self.temperature, dim=1)  # [L,P]
            if greedy:
                fire = (fire_logit > 0) & has_tgt
                tgt_slot = tlogp.argmax(dim=1)
            else:
                fire = torch.bernoulli(torch.sigmoid(fire_logit),
                                       generator=self.generator).bool() & has_tgt
                tgt_slot = torch.multinomial(tlogp.exp(), 1, generator=self.generator).squeeze(1)
            choice = torch.where(fire, tgt_slot + 1, torch.zeros_like(tgt_slot))
            tgt_logp = tlogp.gather(1, tgt_slot.unsqueeze(1)).squeeze(1)
            choice_logp = torch.where(fire, F.logsigmoid(fire_logit) + tgt_logp,
                                      F.logsigmoid(-fire_logit))
        else:
            combined = torch.cat([(hold + self.hold_bias).unsqueeze(1), tl], dim=1)  # [L,1+P]
            logp_all = torch.log_softmax(combined / self.temperature, dim=1)
            if greedy:
                choice = logp_all.argmax(dim=1)
            else:
                choice = torch.multinomial(logp_all.exp(), 1, generator=self.generator).squeeze(1)
            if self.fire_conf > 0.0:
                # force HOLD when the chosen target's probability is below threshold
                chosen_p = logp_all.gather(1, choice.unsqueeze(1)).squeeze(1).exp()
                weak = (choice > 0) & (chosen_p < self.fire_conf)
                choice = torch.where(weak, torch.zeros_like(choice), choice)
            choice_logp = logp_all.gather(1, choice.unsqueeze(1)).squeeze(1)

        launched = choice > 0
        tgt_slot_all = (choice - 1).clamp(min=0)
        amount = torch.full((L,), -1, dtype=torch.long, device=device)
        amount_logp = torch.zeros(L, device=device)
        if bool(launched.any()):
            lb, ls = o_b[launched], o_src[launched]                 # subset lane idx for the head
            lt = tgt_slot_all[launched]
            al = model.amount_logits_batched(emb, ctx, ed_s, lb, ls, lt)  # [L',F]
            alp = torch.log_softmax(al, dim=1)
            if greedy:
                amt = alp.argmax(dim=1)
            else:
                amt = torch.multinomial(alp.exp(), 1, generator=self.generator).squeeze(1)
            amount[launched] = amt
            amount_logp[launched] = alp.gather(1, amt.unsqueeze(1)).squeeze(1)

        # -- assemble per-lane padded launches (one launch per launched owner) --
        # global lane index (gb) for the view/ships lookup + padded scatter into [N,*]
        lb = gb[launched]; ls = o_src[launched]; lt = tgt_slot_all[launched]
        ships_l = view.ships0[game_of][lb, ls].to(torch.float32)
        frac = torch.tensor(AMOUNT_FRACS, device=device)[amount[launched]]
        send = torch.minimum(torch.floor(ships_l),
                             torch.clamp(torch.round(frac * ships_l), min=1.0))
        # absolute ships fired per decision row, aligned to the [L] choice axis
        # (HOLD rows stay 0). Captured here BEFORE the keep/M_CAP filters so it
        # mirrors the policy's intended launch sizes. Diagnostic only.
        send_amt = torch.zeros(L, device=device)
        send_amt[launched] = send
        keep = send >= 1.0
        lb, ls, lt, send = lb[keep], ls[keep], lt[keep], send[keep]
        col = _within_lane_col(lb)
        within = col < M_CAP
        lb, ls, lt, send, col = lb[within], ls[within], lt[within], send[within], col[within]
        Lmax = int(col.max()) + 1 if col.numel() else 0
        src_pad = torch.zeros(N, Lmax, dtype=torch.long, device=device)
        tgt_pad = torch.zeros(N, Lmax, dtype=torch.long, device=device)
        send_pad = torch.zeros(N, Lmax, device=device)
        if Lmax:
            src_pad[lb, col] = ls
            tgt_pad[lb, col] = lt
            send_pad[lb, col] = send
        out = dict(src=src_pad, tgt=tgt_pad, send=send_pad)

        rec = None
        if record:
            rec = PPBatchedTurn(
                feats={k: v.detach() for k, v in f.items()},
                o_b=gb, o_src=o_src, reach=reach, choice=choice, amount=amount,
                choice_logp=choice_logp.detach(), amount_logp=amount_logp.detach(),
                send_amt=send_amt.detach())
        return out, rec

    @torch.no_grad()
    def take_turn(self, view, eng, pid, game_of):
        """Decode every lane and return the engine launch dict. Records the
        learner lanes' decisions for PPO."""
        N = pid.shape[0]
        device = view.x.device
        f = bc_features(view, eng, pid, game_of, self.horizon)
        self.last_f = f

        # route lanes to models; collect padded launches per group, merge.
        idx = (self.lane_model_idx if self.lane_model_idx is not None
               else torch.zeros(N, dtype=torch.long, device=device))
        greedy_lane = (self.lane_greedy if self.lane_greedy is not None
                       else torch.full((N,), bool(self.greedy), device=device))
        P = f["planets"].shape[1]
        src_full = torch.zeros(N, M_CAP, dtype=torch.long, device=device)
        tgt_full = torch.zeros(N, M_CAP, dtype=torch.long, device=device)
        send_full = torch.zeros(N, M_CAP, device=device)
        learner_rec = None
        for mi, m in enumerate(self.lane_models):
            sel = (idx == mi)
            if not bool(sel.any()):
                continue
            # all lanes in this group share a greedy flag in practice (pool sets it);
            # use the group's first lane's flag.
            g = bool(greedy_lane[sel][0])
            out, rec = self._decode_model(m if m is not None else self.model,
                                          f, view, eng, pid, game_of, sel, g,
                                          record=(mi == 0 and self.record))
            Lm = out["src"].shape[1]
            if Lm:
                src_full[:, :Lm] = torch.where(sel.view(N, 1), out["src"], src_full[:, :Lm])
                tgt_full[:, :Lm] = torch.where(sel.view(N, 1), out["tgt"], tgt_full[:, :Lm])
                send_full[:, :Lm] = torch.where(sel.view(N, 1), out["send"], send_full[:, :Lm])
            if mi == 0:
                learner_rec = rec

        launches = self._pack_launches(view, eng, pid, game_of, src_full, tgt_full, send_full)
        self.records.append(learner_rec)
        return launches

    def _pack_launches(self, view, eng, pid, game_of, src_pad, tgt_pad, send_pad):
        """src/tgt slots [N,L] + send [N,L] -> engine launch dict, aiming via the
        planner's batched `_aim`. Drops non-viable (unaimable) launches."""
        device = src_pad.device
        N, L = src_pad.shape
        gl = game_of
        x = view.x[gl]; y = view.y[gl]; radii = view.radii[gl]
        alive0 = view.alive0[gl]
        ids = view.planet_ids[gl]
        active = send_pad >= 1.0                                     # [N,L]
        # one _aim call: S=T=L, only the diagonal (launch l uses src[l],tgt[l]).
        sizes = send_pad.unsqueeze(2).expand(N, L, L).to(x.dtype)
        eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0).expand(N, L, L)
        screen = eye & active.unsqueeze(2)
        angle_st, _eta, viable_st = self.planner._aim(
            x, y, radii, alive0, src_pad, tgt_pad, sizes, view.H, screen_mask=screen)
        di = torch.arange(L, device=device)
        angle = angle_st[:, di, di]                                  # [N,L]
        viable = viable_st[:, di, di]
        valid = active & viable
        src_pid = ids.gather(1, src_pad)
        return self.planner._launch_tensors(src_pid, angle, send_pad, valid, pid, game_of)
