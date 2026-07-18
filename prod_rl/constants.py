"""Tuning knobs, grouped by the phase that consumes them.

Phase-0 (parity) uses none of these; they are declared up front so later
phases change values here rather than scattering literals.
"""

import os

# --- Phase 1: stochastic selection over the planner's candidate list --------
# Softmax temperature over (score + residual). τ→0 recovers argmax
# (deployment). Scores are in ship units, so τ=1 is near-deterministic;
# PPO trains at PPO_TEMPERATURE. 0.5 is the operating point (matches the anchor's
# ANCHOR_TAU=0.5, so rollout and opponents share an exploration regime); the old
# 5.0 over-explored (entropy ~1.3 vs ~0.2) and made training-rollout win rates
# uninterpretable. Eval is always greedy regardless of this.
SCORE_TEMPERATURE = 1.0
PPO_TEMPERATURE = 0.5

# --- Phase 2/3: reward + optimisation (values from archive/rl/config.py) ----
# Default 0.997 (== archive/rl/config.py). Overridable per-run via the PP_GAMMA
# env var so the γ 0.997->0.999 bump can be benchmarked in isolation without an
# edit (set PP_GAMMA=0.999 on the Kaggle run). At 0.997 the terminal ±1 is worth
# ~0.5 @200 turns and ~0.22 @500; 0.999 lets early decisions feel the win.
# Read at import; both rewards_batched and pp_rollout import GAMMA from here, so a
# single env value keeps the PBRS legs (γΦ' and the terminal telescope) consistent.
GAMMA = float(os.environ.get("PP_GAMMA", "0.997"))
TOTAL_TURNS = 500      # engine episodeSteps
GAE_LAMBDA = 0.95
PPO_CLIP = 0.2
ENTROPY_COEF = 1e-3
# KL(π_θ ‖ π_anchor) anchor: annealed strong → weak, but FLOORED (not →0).
# History: in the (archived) residual/script-anchored line, fully releasing this
# made the policy random-walk BELOW baseline (observed 0.625 -> 0.375 once beta
# hit ~0.01), because the shaped-advantage signal is noisy and the anchor doubles
# as a variance leash on noisy updates, not just an anti-forgetting term.
# Per-planet line anchors to the FROZEN BC0 clone instead; BC0 is a good start so
# the anchor is annealed FAST (kl_anneal_iters=40), and the floor is dropped to
# 0.03 — near-fully released (< the observed klBC0 ~0.04, so barely binding) while
# keeping a light leash against that documented down-drift (adv_std ~0.15 here is
# the same noisy-advantage regime that triggered it). Watch the eval curve; if it
# drifts below the BC baseline, raise the floor back.
KL_BETA_START = 1.0
KL_BETA_END = 0.05

# --- Phase 3 rollout efficiency ----------------------------------------------
# Resign rule: adjudicate when |Φ0| exceeds RESIGN_PHI for RESIGN_TURNS
# consecutive turns. Validated offline on the 384-game selfplay dataset:
# at 0.8 there were ZERO sign flips across 768 trajectories and ~60% of
# simulated turns are saved (threshold 0.7 already had 4 flips — do not lower).
RESIGN_PHI = 0.8
RESIGN_TURNS = 3
# Training-episode cap. Set to the engine's own episode limit so every rollout
# runs to a REAL terminal (elimination, or the 500-turn score adjudication -> ±1)
# and nothing is truncated/bootstrapped. With gamma<1 this makes a slow stalemate
# worth ~0.22 (0.997^500) vs a fast decisive win ~0.7, so self-play is pushed to
# CONVERT instead of settling into a passive draw. (Was 200 -> 40-90% of games hit
# the cap before the decisive terminal, starving the launch/aggression signal that
# only the real ±1 carries, since Phi0 is launch-invariant.)
PPO_MAX_TURNS = 500

# The anchor (training opponent AND eval opponent) plays mildly sampled so
# mirror outcomes are not deterministic replays. Calibrated 2026-06-12 (after
# the seat_observation fix): zero-init argmax wins 0.542 vs τ=0.5 (max
# contrast), 0.875 vs τ=1, 0.92 vs τ=3 (anchor too weak — sampling noise on
# ship-unit scores is costly).
ANCHOR_TAU = 0.5

# --- Phase 3+: non-PBRS exploration shaping (default OFF via --shape-coef 0) --
# Φ0-PBRS is policy-invariant -> it carries ZERO exploration push (it only
# reshapes credit, the optimal policy is unchanged). To actively bias EARLY
# training toward aggression (discovering non-BC strategy), an optional dense,
# NON-telescoping reward is added on POSITIVE per-turn deltas of owned planets
# and owned production -- i.e. it rewards the ACT of capturing, not a potential
# difference, so it is intentionally non-invariant. The trainer anneals its
# coefficient to 0 (`--shape-coef` / `--shape-anneal-iters`) so the final
# objective is the sparse ±1 terminal again.
SHAPE_W_CAPTURE = 1.0      # reward per planet captured this turn (Δowned>0 only)
SHAPE_W_PROD = 0.2         # reward per unit of owned-production gained this turn

# --- Staging widening ---------------------------------------------------------
# Extra own-planet (reinforcement/staging) targets appended to the planner's
# shortlist in policy mode. Replay forensics: 73% of competition winners'
# launches are own->own logistics; the plain shortlist covers 23% of them.
# The anchor opponent plays WITHOUT staging (it is the unmodified-π₀ reference).
STAGE_TARGETS = 8

# --- Phase 1 model shape -----------------------------------------------------
RESIDUAL_HIDDEN = 64
# Stop-head bias init: matches ProducerLiteConfig.roi_threshold so the
# zero-weight policy's argmax decode reproduces the scripted stop rule.
STOP_LOGIT_INIT = 1.5
