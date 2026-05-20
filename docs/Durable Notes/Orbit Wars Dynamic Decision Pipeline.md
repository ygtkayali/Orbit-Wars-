# Orbit Wars Dynamic Decision Pipeline

Status: [[Tags/status-active]]
Type: [[design-note]]
Parent:
Related: [[Orbit Wars Agent Layered Pipeline]], [[Orbit Wars Tactical Analysis Model]], [[Orbit Wars Stage Strategy And Target Selection]]
Created: 18-05-2026
Last Reviewed: 18-05-2026
Source: Current agent redesign discussion and `orbit_wars/` package direction
Project Subjects: Orbit Wars agent architecture, tactical assessment, decision context, source-local planning
Tasks: [[neutral-conquest-early-game]]
Reports:

---

## Design Scope

This note describes the high-level decision pipeline for the newer Orbit Wars agent design.

The design replaces a single global stage/mode switch with a layered system:

1. assess the current world,
2. build a decision context,
3. interpret local source roles,
4. plan intents,
5. execute legal moves.

This note does not define support behavior in detail. Support is intentionally deferred until the simpler early neutral-conquest loop is better understood.

## Context

The previous agent relied too much on global stage and posture labels such as early, mid, late, defend, press, or finish.

Those labels are still useful as summary signals, but they are too coarse to control every planet. Orbit Wars maps are symmetric, dynamic, and spatial. Two owned planets can need different behavior on the same turn:

- a safe static planet may be best used for efficient neutral expansion,
- an orbiting planet may be entering a contested area,
- a frontier planet may need to hold ships,
- a captured neutral may be valuable only if it remains connected to the local position.

The new design treats global mode as context, not command.

## Chosen Design

The agent should use a layered decision pipeline.

### 1. Assessment Layer

The assessment layer answers:

```text
What is the world like right now?
```

It should gather factual and semi-factual reports every turn:

- threats against owned planets,
- neutral opportunities,
- enemy opportunities,
- tempo and production state,
- source facts for each owned planet.

Assessment should avoid making final strategic commitments. It can rank, summarize, and expose signals, but it should not decide that the whole agent must expand, attack, or defend.

### 2. Decision Context Layer

The decision context answers:

```text
What matters most right now?
```

It synthesizes the assessments into a global bias:

- current stage as a descriptive signal,
- aggression level or posture,
- priority order such as defend, expand, attack,
- retention and enemy-awareness settings,
- target pools for each broad intent type.

This layer should not be a hard stage gate. Early, mid, and late remain useful descriptions, but they should not force all planets into the same action pattern.

### 3. Source-Local Context Layer

The source-local layer answers:

```text
What is this planet's local role right now?
```

Each owned planet gets a local interpretation based on source facts and decision context.

Examples:

- `defend`: direct threat or critical local danger,
- `hold`: exposed or locally risky position,
- `expand`: good source for local neutral capture,
- `attack`: good source for pressure or finish behavior,
- `support`: reserved as a future label, not currently a full behavior.

The important design point is that source roles are local. A single global mode should not force every owned planet into the same behavior.

### 4. Action Planning Layer

The planning layer answers:

```text
Given priorities and local roles, who sends what where?
```

Planning should produce intents, not raw moves.

Existing intent categories remain useful:

- `reinforce`,
- `expand`,
- `attack`.

The planner should reuse existing capture and safety machinery where possible:

- inbound friendly ships,
- inbound enemy ships,
- target ledger,
- capture need,
- future garrison,
- race-adjusted neutral garrison,
- source reserve.

### 5. Execution Layer

The execution layer answers:

```text
How do these intents become legal launches?
```

Execution handles aiming, movement legality, launch buffers, final ship counts, and dropped moves. It should not own the strategic reason for a move.

## Rationale

The layered design makes the agent easier to reason about because each layer has a narrower job.

The main benefit is not visual cleanliness. The benefit is that tactical conflicts become explicit:

- expand versus defend,
- local safety versus global aggression,
- neutral tempo versus overcommitment,
- enemy pressure versus economy growth,
- source-specific usefulness versus global target ranking.

This matters especially for neutral conquest. Because maps are symmetric, global neutral ranking is often less important than local efficiency. The agent needs to decide whether a source can capture a nearby neutral efficiently, whether the timing is good, and whether the captured planet becomes part of a coherent local position.

## Alternatives Considered

### Single Global Mode

A single global mode is simple, but too blunt.

It cannot express cases where one planet should expand while another should hold or attack. It also hides why a local move is good or bad.

### Fixed Orbit Penalty

A fixed penalty for orbiting planets was rejected.

Orbiting planets are not inherently bad. Some maps are mostly orbital, and penalizing orbiting targets globally would reject the real expansion path. The better abstraction is cohesion: whether a target remains connected to useful allied influence and future expansion paths.

### Global Neutral Ranking

Global neutral ranking is useful as a diagnostic, but should not be the primary early-game neutral planner.

For symmetric maps, each side often has equivalent high-value neutrals. The useful decision is usually local: which source-target capture creates the best tempo and local position.

## Constraints

- Do not let stage labels become hard global switches again.
- Keep assessment facts separate from strategic interpretation.
- Keep source-local roles separate from raw source facts.
- Avoid fixed orbit penalties.
- Keep support behavior out of this design until the early neutral loop is understood.
- Preserve existing capture legality and need machinery unless a specific failure is proven.
- Prefer traceable components over opaque scoring changes.

## Technical Shape

Current intended module responsibilities:

- `constants.py`: shared numeric parameters.
- `geometry.py`: pure math, movement, orbit, aiming, and collision helpers.
- `state.py`: `GameState` construction and observation normalization.
- `analysis.py`: reusable tactical primitives such as threat waves, inbound ships, target ledger, and local security.
- `assessment.py`: world-state reports, opportunity facts, tempo, and source facts.
- `strategy.py`: decision context, source-local interpretation, planning, and intent creation.
- `execution.py`: convert intents to moves.
- `agent.py`: entry point.

The current design direction is:

```text
GameState
  -> SituationReport
  -> DecisionContext
  -> SourceContext
  -> Intent list
  -> Move list
```

## Dynamic Behavior

The system should be dynamic in two ways.

First, priorities should adapt to the current situation. The agent should be able to expand while behind on production, defend when real threats exist, or attack when enemy opportunities are strong.

Second, individual sources should adapt locally. A safe static source, an exposed orbiting source, and a newly captured frontier source should not be treated as identical just because the global posture has one label.

The long-term goal is not to remove global context. The goal is to make global context a bias that local planning can interpret.

## Current Working Focus

The current working focus is early neutral conquest.

The neutral loop should be developed before reopening support behavior. The first useful neutral-conquest step is traceable source-target candidate evaluation:

- needed ships,
- available ships,
- ETA,
- race timing,
- production value,
- tempo value,
- ship efficiency,
- cohesion,
- local chain value,
- reject reason.

This should start as trace-first work so scoring components can be inspected before they control behavior.

## Impacted Project Subjects

- agent layered pipeline,
- tactical assessment model,
- stage and target selection,
- neutral conquest,
- intent execution and validation.

## Open Questions

- What cohesion formula best captures whether a neutral target becomes part of a useful local position?
- How much should early expansion value faster capture from sending extra ships?
- When should source-local roles affect reserves versus target eligibility?
- When should assessment scores become planner authority instead of trace diagnostics?

## Review Notes

This note intentionally supersedes stale high-level architecture descriptions for the current redesign direction. Older notes may still contain useful mechanics or historical context, but this note should be treated as the current high-level design frame for the dynamic decision pipeline.

