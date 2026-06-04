"""RL strategic-planner package for Orbit Wars.

Replaces the strategic planning layer (`plan_assignments` -> `[Intent]`) with a
learned policy. Everything downstream (geometry, angle solving, fleet speed,
move compilation, pending tracking) is deterministic and **ported into rl/**, so
this package is fully self-contained (no runtime `main_agent` import — easy to
bundle for a Kaggle submission). `main_agent` is left untouched.

See RL_ROADMAP.md (Phase 0-1 build plan) for the contract this implements.
"""
