# Posture Source Role Transition Packet

Status: approval_pending
Uncertainty: proposed

## Objective

Replace the current coarse posture/stage governance with a clearer two-layer decision model:

- global assessment decides empire-level pressure and intent weights,
- strategy assigns source-specific roles and uses those roles to choose local actions.

The goal is to make early/mid behavior easier to reason about without forcing one global posture to apply to every planet.

## Current Problem

The current system has useful global assessment data, but most behavior is still governed by scattered stage/posture checks:

- `combat_posture()` creates one global mode such as `defend`, `balanced`, `press`, or `finish`.
- `build_decision_context()` maps stage/posture into broad priorities and target pools.
- `build_source_contexts()` assigns a simple `local_priority`, but source roles are still mostly derived from global stage/posture.
- `_source_priority_allows()`, `_source_reserve()`, `_use_local_strike_group()`, and `score_target()` each carry separate pieces of governance.

This makes the map-dynamic case hard to express. A static corner planet, an exposed orbiting planet, and an orbiting pair should not all inherit the same action policy just because the global posture says `defend` or `attack`.

## Proposed Architecture

### Layer 1: Global Directive

Add a global directive derived from `SituationReport`.

This should describe empire-level needs, not hard target pools:

- `growth_weight`
- `defense_weight`
- `attack_weight`
- `support_weight`
- `risk_tolerance`
- `tempo_label`

Inputs should come from:

- `report.tempo.prod_behind`
- `report.tempo.exchange_behind`
- `report.tempo.neutral_fraction`
- `report.total_net_threat`
- `report.critical_threats`
- top neutral and enemy opportunity quality
- current stage

Status: proposed.

### Layer 2: Source Role

Expand `SourceContext` from one `local_priority` into an explicit role policy.

Proposed fields:

```python
role: str
allowed_actions: tuple[str, ...]
reserve_mult: float
target_bias: dict[str, float]
reason: str
```

Example roles:

- `threatened_defender`
- `orbiting_front_hold`
- `orbiting_front_attack`
- `orbiting_pair_attacker`
- `safe_expander`
- `rear_support`
- `balanced_source`

Status: proposed.

### Layer 3: Local Action Scoring

Strategy should combine:

- global directive action weight,
- source role action permission,
- source-local ETA and available ships,
- global target assessment score,
- local target bias.

This should eventually replace scattered hard checks such as:

- `posture.enemy_only`,
- stage-specific target pool filtering,
- binary `_source_priority_allows()`,
- separate early/mid scoring branches that do not share the same policy model.

Status: proposed.

## Expected Change Surfaces

### `orbit_wars/assessment.py`

Likely changes:

- Add a `GlobalDirective` dataclass or equivalent.
- Add an assessment function that derives directive weights from `SituationReport`.
- Optionally add fields needed for source roles, such as local neighbor counts or orbiting-front grouping.

Avoid in first pass:

- changing target score formulas,
- changing threat math,
- changing neutral opportunity scoring.

### `orbit_wars/strategy.py`

Likely changes:

- Replace or wrap `Posture` with a directive-aware structure.
- Expand `DecisionContext` to include `directive`.
- Expand `SourceContext` with role, allowed actions, and target biases.
- Centralize role assignment in `build_source_contexts()`.
- Replace `_source_priority_allows()` with an action policy helper.
- Add a source-local target score wrapper that applies directive and role weights.

Avoid in first pass:

- rewriting `_capture_option()`,
- rewriting execution,
- changing aim logic,
- changing cooperative strike mechanics beyond reading source role permissions.

### `orbit_wars/constants.py`

Likely changes:

- Add a small set of role/action weights.
- Keep constants minimal until metrics show which knobs matter.

Avoid in first pass:

- large tuning table,
- many stage-specific constants.

### `orbit_wars/execution.py`

No intended changes in first pass.

Execution should continue translating intents into moves. This transition should happen in assessment/strategy first.

## Transition Plan

### Step 1: Introduce Directive Without Changing Behavior

Add a directive object and trace it.

The first version should mirror current posture behavior closely:

- `defend` posture maps to high defense weight and low attack risk.
- `balanced` maps to moderate growth/attack.
- `press` maps to higher attack.
- `finish` maps to high attack and low growth.

Acceptance:

- Existing tests run.
- Trace shows directive values.
- Intent output should remain effectively unchanged.

Status: proposed.

### Step 2: Expand SourceContext Without Changing Permissions

Add source roles and allowed action fields while preserving current behavior.

Example mapping:

- current `local_priority="defend"` becomes `role="threatened_defender"`, allowed `("defend",)`.
- current exposed orbiting `hold` becomes `role="orbiting_front_hold"`, allowed `("defend", "support", "attack")` initially gated by weights.
- current expand source becomes `role="safe_expander"` or `balanced_source`.

Acceptance:

- Trace shows role, allowed actions, reserve multiplier, reason.
- `_source_priority_allows()` can still be backed by existing local priority semantics during transition.

Status: proposed.

### Step 3: Centralize Action Policy

Create one helper for source action policy:

```python
source_action_weight(src_ctx, directive, action) -> float
```

This helper should replace scattered binary checks over time.

Initial behavior:

- return `0.0` for disallowed actions,
- return current allowed/disallowed equivalent otherwise,
- later incorporate directive weights and role biases.

Acceptance:

- No broad behavior change yet.
- Policy trace can explain why a source can expand, attack, support, or hold.

Status: proposed.

### Step 4: Use Role Policy For Midgame First

Apply the new policy only to midgame source decisions first.

Reason:

- Current metrics show collapse begins around turn 100.
- Early game is sensitive and should not be disturbed until the policy shape is stable.

Expected behavior:

- static/rear safe sources can continue expanding if global growth is needed,
- exposed orbiting sources bias defense/support/near attacks,
- orbiting pairs can attack locally when they have enough combined ships,
- global posture no longer makes all sources enemy-only or all sources defensive.

Acceptance:

- Compare `test_agent.py --n 25 --turns 120`.
- Look for improved turn-100 production and planet delta without a large turn-40 regression.

Status: proposed.

### Step 5: Retire Old Posture Gates Gradually

Only after Step 4 shows stable behavior:

- remove or reduce `posture.enemy_only`,
- replace stage-specific target pool decisions with directive/action policy,
- convert `score_target()` into a lower-level target-value function used by role-aware scoring.

Acceptance:

- No unexplained trace-only assessment fields remain for source decisions.
- Role traces explain most local behavior.

Status: proposed.

## Non-Goals

- Do not retune neutral scoring in this packet.
- Do not change execution or aiming.
- Do not rewrite cooperative strike allocation.
- Do not optimize late-game finish behavior yet.
- Do not add new dependencies.

## Risks

- Behavior drift: replacing posture too quickly can degrade early game.
- Trace noise: role/directive tracing can become unreadable if every score component is printed.
- Overfitting roles: too many roles will recreate the current scattered governance under new names.
- Midgame expansion can over-correct and ignore attack windows if growth weight is too high.

## Recommended First Implementation Slice

Implement Steps 1 and 2 only:

- add directive dataclass,
- derive directive from current posture/report,
- expand source context with role and allowed actions,
- update trace output,
- keep behavior equivalent.

This creates the new control surface without changing target selection yet.

After that, Step 4 can be a separate approved packet focused on applying the policy to midgame source decisions.

## Verification Plan

Run:

```bash
python3 -m compileall orbit_wars
python3 test_agent.py --n 3 --turns 120 --workers 1
```

For behavior-changing follow-up slices, run:

```bash
python3 test_agent.py --n 25 --turns 120 --workers 1
python3 analyze_agent.py --seed 0 --new-side p0 --workers 1
```

## Open Questions

- unclear: Should `Posture` be kept as a compatibility wrapper during transition, or renamed immediately to `GlobalDirective`?
- unclear: Should `hold` be modeled as an action, a role, or only a reserve policy?
- unclear: Should orbiting-pair detection live in assessment globally or in strategy as source-local grouping?

## Approval Gate

This packet is not approved for implementation yet.

Recommended approval target:

Approve only Step 1 and Step 2 as the first implementation slice.
