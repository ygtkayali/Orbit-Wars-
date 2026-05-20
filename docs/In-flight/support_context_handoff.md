# Orbit Wars Agent Context Handoff

Status: active
Last updated: 2026-05-18

## Current Direction

The agent is being moved from a single global stage/mode model toward a layered
decision system:

1. `assessment.py` answers what the world looks like now.
2. `strategy.py` turns those facts into decision context, source roles, and intents.
3. `execution.py` turns intents into legal moves.

Support behavior is intentionally shelved for now. Do not add proactive support
logic until the current source-context behavior is understood from traces.

## Current Architecture State

- `assessment.py`
  - Builds `SituationReport` every turn.
  - Includes threat, neutral opportunity, enemy opportunity, tempo, and source
    assessments.
  - `SourceAssessment` is factual only: orbiting/static, threatened/exposed,
    security, net threat, and enemy ETA.

- `strategy.py`
  - Builds `DecisionContext`.
  - Converts source facts into `SourceContext` roles and reserve multipliers.
  - Current local roles: `defend`, `hold`, `support`, `expand`, `attack`.
  - `support` is only a label/reserve bias right now; it does not create support
    intents.

- `execution.py`
  - Still consumes intents without knowing the full decision context.
  - Still derives stage through `game_stage(gs)` for execution-time buffers.

## Current Test Signal

Recent checks passed:

```bash
rtk python3 -m compileall main.py orbit_wars
rtk python3 test_agent.py --n 1 --turns 20
rtk python3 test_agent.py --n 5 --turns 150
```

The 5-seed smoke result was:

```text
4W / 6L / 0D / 0E
avg final ship delta: -126
```

This is weaker than desired. Treat the current source-context behavior as
experimental, not settled.

## Trace Findings

Trace sampling on `seed=0` showed the trace is useful.

At turn 80:

- The agent was production behind.
- A critical orbiting planet had `net=20`, `eta=1`.
- Defense could not arrive in time.
- Defensive pressure halted offense.
- A reinforcement intent later failed aiming in execution.

At turn 120:

- The agent was far behind in production and ships.
- Two orbiting planets were both threatened and exposed.
- A static planet was labeled `support`, but no proactive support behavior exists.
- The agent produced no useful moves.

Interpretation: source roles identify local danger, but the system does not yet
convert those roles into a useful support or recovery action.

## Shelved Support Notes

Support should be request-driven, not source-role-driven.

Avoid this model:

```text
source is support -> must send support this turn
```

Prefer this model later:

```text
valuable ally has a support request -> nearby eligible source may satisfy it
```

Support requests should consider:

- urgency / ETA,
- target value,
- survivability after support,
- helper distance and arrival time,
- helper reserve safety,
- whether the support amount is enough to matter.

Existing reusable functions:

- `inbound_friendly_ships(...)`
- `_required_garrison(...)`
- `threat_info(...)`
- `intercept_travel_turns(...)`
- `_target_ledger`

Do not implement this next unless explicitly choosing to reopen support.

## Recommended Next Move

Do trace-based diagnosis before adding more behavior.

Suggested next steps:

1. Inspect one losing seed around turns 40, 80, and 120.
2. Decide whether local reserve multipliers are starving expansion/attack.
3. Tune or disable local reserve effects before adding new support behavior.
4. Keep each behavior change small and rerun:

```bash
rtk python3 test_agent.py --n 5 --turns 150
```

