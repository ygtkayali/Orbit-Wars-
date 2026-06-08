# Edge-Augmented Source Head (opt-in) — Implementation Report

- Type: implementation-report
- Status: completed
- Task ID: edge-augmented-source-head
- Task Status: settled
- Related artifact: direct user request "Add the edge to source head" (lever #1 from `project-source-head-design-lever`)
- Date: 2026-06-06
- Implementer: project-implementer

## Summary of Change

Gave `BCPolicy`'s source head optional relational context, behind an **opt-in `source_edges` flag (default `False`)**. When on, each candidate source planet's outgoing edges (`edges[src,·]`) are encoded with the existing `self.edge` and **masked mean+max pooled over target rows**, then added into the source pre-activation — injecting the "what attack options does this planet have" signal that the mean-pooled context drops.

Matched-budget single-game A/B (game `78457314`, ~1,400 steps): the edge head converges the source head **~8–10 pts faster** (62.9% vs 51.5% launch_exact at ~350 steps; 88.0% vs 77.2% at ~1,050), with the gap closing toward the same ~98% asymptote by ~1,400 steps. Effect = **faster source convergence, not a higher ceiling**.

## Files Touched

- `rl/train_bc.py` — `BCPolicy.__init__` gains `source_edges=False` + `self.source_edge` (only when on); `source_logits` gains optional `edges`/`planet_mask` and a new `_source_edge_summary` pooling helper; the two training/eval call sites (`_train_batch`, `_eval_batch`) pass `edges`/`planet_mask`.
- `rl/policy.py` — the two `source_logits` decode call sites pass `edges`/`planet_mask` (so a flag-on model decodes consistently; no-op when off).
- `rl/policies/bc.py` — the `source_logits` decode call site passes `edges`/`planet_mask`.
- `rl/probe_single_game.py` — A1 constructs `source_edges=True` by default; new `--plain-source` flag to A/B; prints/param-count reflect the flag.
- **`rl/model.py` deliberately untouched** — `ActorCritic(BCPolicy)` inherits the new default-off param via `super().__init__(hidden=hidden)`.

## Why These Changes Were Made

Implements the design memory's lever #1 (relational source context) using the already-computed `edges` tensor and the existing edge encoder — the smallest change that adds the signal. **Opt-in/default-off** was chosen (and surfaced to the user before coding) because the source head is shared by the frozen PPO `ActorCritic` / league and all saved checkpoints ([[project-bc-warmstart-fails-real-gate]] freezes the league); default-off keeps every one of those byte-identical. No `config.CONTRACT_VERSION` bump because features/cache are unchanged (only the model consumes the existing edges differently).

## Outcome Against Acceptance Criteria

- **Default-off invariance: `decided` ✅** — `BCPolicy(hidden=128)` = 210,185 params (identical to legacy), no `source_edge` state-dict key. Existing `bc_auto_single_player.pt` loads cleanly via `load_actor_critic` (strict non-critic-key check passes). League/ActorCritic/checkpoints untouched.
- **Decode-path safety: `decided` ✅** — with flag off, passing `edges`/`mask` to `source_logits` is a verified no-op (`with==without edges`); with flag on the output changes; both finite (`-1e9` masked-max sentinel safe), shape `[1, P]`.
- **End-to-end train/eval: `decided` ✅** — both flag states build the dataset, train (backprop through `_source_edge_summary`), eval, and recover.
- **Edge head helps source convergence: `decided` (narrow) ✅** — on this game at matched budget, ON beats OFF on source/launch_exact at every checkpoint through ~1,050 steps; same asymptote.

## Checks Run

- Compile (ast.parse) on all 4 touched files — pass.
- Default-off param-count + state-dict-key invariance — pass (210,185, no new keys).
- `load_actor_critic('rl/checkpoints/bc_auto_single_player.pt')` — loads OK.
- Decode forward smoke on a real observation, both flag states — off is a no-op, on changes output, both finite, shape `[1,P]`.
- A1 matched-budget A/B (ON vs `--plain-source`), 200 epochs / batch 16 / lr 1e-3 — both exit 0; trajectories captured.
- **Not run: `rl/tests/` (pytest is not installed in this environment).** Substituted the direct forward/decode + checkpoint-load checks above. This is a gap — the equivalence tests (`test_port_equivalence`, `test_opponent_equivalence`) should be run wherever pytest is available before any promotion to default-on.

## Assumptions Introduced

- **Pooling = masked mean + masked max** over target rows, concatenated → `Linear(2*hidden, hidden)` (`decided`, reversible). Mean = average reachability, max = best single option. `-1e9` sentinel for masked max (finite, no nan).
- **Reuse `self.edge`** (shared with target/amount heads) rather than a new edge encoder — fewer params, consistent with existing architecture.
- **Probe defaults `source_edges=True`** (the user asked to add it); `--plain-source` restores the baseline for A/B.
- **No contract/cache bump** — consumes the existing `edges` tensor; BC dataset cache stays valid.

## Unresolved Issues

- **Generalization (multi-game) A/B is unrun** (`unclear`) — A1 shows only single-game, single-seed faster convergence. Whether the edge-source head improves source accuracy *across games* (the actual payoff per [[project-source-head-design-lever]]) is unmeasured. Do not promote to default-on or wire into the league actor until a multi-game A/B confirms.
- **pytest unavailable here** — the equivalence test suite was not run; do so before promotion.
- The flag is **probe-only on** by default; nothing in the deployed path enables it. Promotion (flip default, BC-init the ActorCritic with edge weights) is a separate, gated decision.

## Review / Sync Follow-up

- `proposed` (review/sync, not yet written): single-game evidence that the edge-source lever speeds source convergence ~8–10 pts at matched budget; refines [[project-source-head-design-lever]]. Promote to a durable design note only after the multi-game A/B.
- League/checkpoints/`model.py` untouched; [[feedback-edit-main-agent-only]] respected (RL offline tooling, not the game agent).
- Recommended next step: multi-game BC A/B (source-head accuracy ON vs OFF across many games), then decide promotion.
