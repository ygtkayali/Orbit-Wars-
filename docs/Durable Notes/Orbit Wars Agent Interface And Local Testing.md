# Orbit Wars Agent Interface And Local Testing

Status: [[status-active]]
Type: [[design-note]]
Related: [[Data Inventory]], [[Data Validation Notes]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Submission And Monitoring Workflow]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Agent input/output contract and local testing workflow for Orbit Wars.

## Agent Contract

The submission must expose an `agent(obs)` function that returns a list of moves.

Each move is:

```text
[from_planet_id, direction_angle, num_ships]
```

- `from_planet_id`: id of a planet owned by the agent.
- `direction_angle`: radians, where `0` points right and `pi/2` points down.
- `num_ships`: integer ships to launch.
- Returning `[]` takes no action.

Agents may issue multiple launches from the same or different owned planets in one turn, but cannot launch more ships than currently available.

## Observation Fields

| Field | Meaning |
| --- | --- |
| `planets` | all planets and comets as `[id, owner, x, y, radius, ships, production]` |
| `fleets` | active fleets as `[id, owner, x, y, angle, from_planet_id, ships]` |
| `player` | current player id |
| `angular_velocity` | orbiting planet rotation speed |
| `initial_planets` | initial planet positions |
| `comets` | active comet group data with paths and path index |
| `comet_planet_ids` | ids that identify comets in the planets array |
| `remainingOverageTime` | remaining overage time budget |

The environment exports convenience named tuples:

```python
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet, Fleet, CENTER, ROTATION_RADIUS_LIMIT
```

## Local Environment

Install requirement:

```bash
pip install "kaggle-environments>=1.28.0"
```

Basic local run:

```python
from kaggle_environments import make

env = make("orbit_wars", configuration={"seed": 42}, debug=True)
env.run(["orbit-wars/main.py", "random"])

final = env.steps[-1]
for i, s in enumerate(final):
    print(f"Player {i}: reward={s.reward}, status={s.status}")
```

Notebook render:

```python
env.render(mode="ipython", width=800, height=600)
```

## Initial Smoke Test Goal

Decided:

- First local test confirmed `orbit-wars/main.py` imports, returns a list, and completes episodes against `random`.
- The current baseline is the competition-provided Nearest Planet Sniper agent.
- The first baseline does not need to be strategically strong.

Proposed:

- Run several fixed seeds after every policy change.
- Track reward/status, final ship totals, invalid actions, and timeout or exception logs.
- Add a minimal parser wrapper for dict-like and object-like observations if needed.
- Decide whether to keep source under `orbit-wars/` and package it into root-level `main.py` only at submission time.

## Current Smoke Test Results

- Environment: `conda run --no-capture-output -n base`.
- Dependency installed: `kaggle-environments==1.29.1`.
- Syntax check: `python3 -m py_compile orbit-wars/main.py` passed.
- 1v1 seed `42` against `random`: agent 0 reward `1`, both statuses `DONE`.
- 1v1 seeds `0-4` against `random`: rewards `[-1, 1, 1, -1, 1]`, all statuses `DONE`.
- 4-player FFA seed `42` against three `random` agents: agent 0 reward `1`, all statuses `DONE`.

## Open Questions

- Which local seed set should become the stable regression suite?
- Should local tests include 4-player FFA from the start, or begin with 1v1 only?
- Where should replay and log artifacts be stored?
