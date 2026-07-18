"""V4.1: batched policy driver — the arena counterpart of prod_rl.driver.

Wires the residual policy into the batched planner's two hooks for all N lanes
at once:

  score_adjust(planner, loc) -> [N, C] adjusted score (base + residual, masked).
  select_fn(planner, masked, fire, best, w) -> (fire[N], best[N]) per greedy
    iteration: per lane sample/argmax over Categorical([masked ; stop]/tau);
    the stop logit (not the scripted roi_threshold) owns the stop decision.

Per turn it records the batched TurnRecord (features, base_score, per-iteration
masks/actions/logprobs/active) so a later PPO recompute (V4.3) can replay the
exact selection log-probs under new theta — the greedy mask evolution depends
only on which candidates were picked, never on theta, so replay is exact.

Zero-init model + greedy == the scripted planner (verify_driver.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from ..constants import SCORE_TEMPERATURE, STOP_LOGIT_INIT
from .features_batched import candidate_features_batched
from .planner_batch import stable_argmax


@dataclass
class BatchedTurnRecord:
    turn: int
    features: Tensor                       # [N, C, F]
    base_score: Tensor                     # [N, C]; -inf invalid
    masks: list = field(default_factory=list)     # per-iter [N, C] bool (finite/selectable)
    actions: list = field(default_factory=list)   # per-iter [N] long in [0..C] (C == stop)
    logprobs: list = field(default_factory=list)  # per-iter [N] float at rollout theta
    active: list = field(default_factory=list)    # per-iter [N] bool (lane chose this iter)


class BatchedResidualDriver:
    """Batched policy driver. Single-model by default; pass ``lane_models`` +
    ``lane_model_idx`` (+ optional per-lane ``lane_tau``) for league routing —
    each lane runs its assigned model (``None`` == scripted: zero residual,
    constant stop logit), so a self-play learner and frozen-pool opponents share
    one planner call. Records every lane; the collector keeps only learner lanes.
    """

    def __init__(self, model, *, temperature: float = SCORE_TEMPERATURE,
                 greedy: bool = False, generator: torch.Generator | None = None,
                 lane_models: list | None = None, lane_model_idx: Tensor | None = None,
                 lane_tau: Tensor | None = None, lane_greedy: Tensor | None = None):
        self.model = model
        self.models = lane_models if lane_models is not None else [model]
        self.lane_idx = lane_model_idx          # [N] long, or None (single model)
        self.lane_tau = lane_tau                # [N] float, or None (scalar tau)
        self.lane_greedy = lane_greedy          # [N] bool, or None (use self.greedy)
        self.tau = float(temperature)
        self.greedy = greedy
        self.generator = generator
        self.records: list[BatchedTurnRecord] = []
        self._cur: BatchedTurnRecord | None = None
        self._cur_emb: Tensor | None = None
        self._stopped: Tensor | None = None
        self._turn = 0

    def reset(self):
        self.records = []
        self._cur = None
        self._cur_emb = None
        self._stopped = None
        self._turn = 0

    # -- per-lane routing helpers ----------------------------------------------
    def _embed(self, feats):
        """Compute candidate embeddings + residual ONCE per turn (routed).

        Returns (emb [N,C,H], resid [N,C]). emb is reused for the stop pool every
        greedy iteration (it does not depend on the iteration mask), so the body
        MLP runs once per turn instead of W+1 times.
        """
        N, C, _ = feats.shape
        if self.lane_idx is None:
            m = self.models[0]
            if m is None:
                z = torch.zeros(N, C, dtype=feats.dtype, device=feats.device)
                return None, z
            emb = m.body(feats)
            return emb, m.head(emb).squeeze(-1)
        hid = next(m.head.in_features for m in self.models if m is not None)
        emb = torch.zeros(N, C, hid, dtype=feats.dtype, device=feats.device)
        resid = torch.zeros(N, C, dtype=feats.dtype, device=feats.device)
        for k, m in enumerate(self.models):
            if m is None:
                continue
            lanes = self.lane_idx == k
            if bool(lanes.any()):
                e = m.body(feats[lanes])
                emb[lanes] = e
                resid[lanes] = m.head(e).squeeze(-1)
        return emb, resid

    def _stop_logit(self, emb, finite) -> Tensor:
        """[N] per-lane stop logit from cached emb; None-model lanes -> STOP_LOGIT_INIT."""
        def pooled_stop(m, e, fin):
            mm = fin.to(e.dtype).unsqueeze(-1)
            pooled = (e * mm).sum(dim=1) / mm.sum(dim=1).clamp(min=1.0)
            return m.stop_head(pooled).squeeze(-1)
        if self.lane_idx is None:
            m = self.models[0]
            if m is None or emb is None:
                return torch.full((finite.shape[0],), float(STOP_LOGIT_INIT),
                                  dtype=finite.dtype if finite.is_floating_point()
                                  else torch.float32, device=finite.device)
            return pooled_stop(m, emb, finite)
        out = torch.full((emb.shape[0],), float(STOP_LOGIT_INIT),
                         dtype=emb.dtype, device=emb.device)
        for k, m in enumerate(self.models):
            if m is None:
                continue
            lanes = self.lane_idx == k
            if bool(lanes.any()):
                out[lanes] = pooled_stop(m, emb[lanes], finite[lanes])
        return out

    def _tau(self, N, device):
        return self.lane_tau.view(N, 1) if self.lane_tau is not None else self.tau

    # -- planner-facing hooks --------------------------------------------------
    def score_adjust(self, planner, loc) -> Tensor:
        feats = candidate_features_batched(planner, loc)        # [N, C, F]
        base = loc["score"].detach().clone()                    # [N, C]
        N = base.shape[0]
        self._cur = BatchedTurnRecord(turn=self._turn, features=feats, base_score=base)
        self._stopped = torch.zeros(N, dtype=torch.bool, device=base.device)
        with torch.no_grad():
            emb, resid = self._embed(feats)                     # [N,C,H], [N,C]
        self._cur_emb = emb
        valid = torch.isfinite(base)
        return torch.where(valid, base + resid, base)

    def select_fn(self, planner, masked, fire, best, w):
        rec = self._cur
        assert rec is not None
        N, C = masked.shape
        finite = torch.isfinite(masked)                         # [N, C]
        any_avail = finite.any(dim=1)
        active = any_avail & ~self._stopped
        with torch.no_grad():
            stop = self._stop_logit(self._cur_emb, finite)      # [N], cached emb
            logits = torch.cat([masked, stop.view(N, 1)], dim=1) / self._tau(N, masked.device)
            logp = torch.log_softmax(logits, dim=1)
            if self.lane_greedy is not None:
                arg = stable_argmax(logits)
                probs = torch.softmax(logits, dim=1)
                smp = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
                choice = torch.where(self.lane_greedy, arg, smp)
            elif self.greedy:
                choice = stable_argmax(logits)                  # [N]
            else:
                probs = torch.softmax(logits, dim=1)
                choice = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
            choice = torch.where(active, choice, torch.full_like(choice, C))
        chosen_logp = logp.gather(1, choice.view(N, 1)).squeeze(1)
        rec.masks.append(finite.clone())
        rec.actions.append(choice.clone())
        rec.logprobs.append(chosen_logp.clone())
        rec.active.append(active.clone())
        new_fire = active & (choice < C)
        self._stopped = self._stopped | (active & (choice == C)) | (~any_avail)
        new_best = torch.where(new_fire, choice, best)
        return new_fire, new_best

    # -- env-facing ------------------------------------------------------------
    def take_turn_record(self):
        rec, self._cur = self._cur, None
        self._turn += 1
        if rec is not None and rec.masks:
            self.records.append(rec)
        return rec
