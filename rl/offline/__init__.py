"""Offline (dev-only) harness for the RL strategic planner.

Phase-0 de-risk track from RL_ROADMAP.md: fit the shaping potential Phi_win
(calibrated P(win|s)) and the feature-importance report from top-agent
competition logs, plus the action-inversion gate that decides whether logged
[from, angle, ships] moves map onto the (source, target, amount) action schema.

This package imports `rl.*` only (self-contained physics/features) so the same
code paths run at RL inference time. It is NOT part of the Kaggle submission
bundle; offline-only deps (lightgbm, pandas, pyarrow, scikit-learn) live here.
"""
