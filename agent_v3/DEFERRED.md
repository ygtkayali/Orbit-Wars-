# agent_v3 deferred items

Things we knowingly punted on while building agent_v3, so they don't get
lost between sessions. Each entry: what, where, why deferred, when to
revisit.

## Calibration (touch after first self-play results)

- **Strength proxy** = `ships + 5 * production` in `field.py:_strength`.
  The `5` is a short-horizon production weight, picked by intuition.
  Revisit after self-play shows whether ally/enemy pressures rank planets
  the way we want.

- **Role thresholds** in `field.py`: `FRONT_RADIUS=30`, `MID_RADIUS=55`,
  `NEUTRAL_REACH=25`, `INFLUENCE_HALFLIFE=30`. Tuned for a 100×100 board
  with the sun at (50,50). Revisit once stage detection lands and we can
  inspect the distribution of role labels across replays.

- **StageWeights defaults** in `scoring.py`: `prod_exp=1.2`,
  `capture_owner_bonus_enemy=1.3`, `defend_value_floor=50`,
  `reinforce_value_share=0.4`, `urgency_floor=0.6`, `deadline_horizon=25`.
  Approximate main.py mid-game. Each stage profile lives in `weights.py`
  (not yet built); tune per stage during self-play.

- **Reinforce REACH=45** is a hard-coded constant inside
  `objectives.py:_best_capture_within_reach`. Should migrate to
  `StageWeights` once tuning begins.

## Allocator v0 simplifications

- **Demand model is naive sum-by-ETA.** `allocator._demand_for` computes
  `defenders_at(eta_first_arrival) + 1 - inbound_by_eta`. It does not
  simulate the actual battle sequence (first arrival wins → planet
  flips → production switches owner). A correct model: walk arrivals in
  time order, swap garrison side when a side wins, recompute production.
  Add when self-play shows over- or under-commitment cases.

- **All launches happen at the current turn.** The schedule supports
  `launch_turn` per arrival, but the allocator only emits "launch now".
  Delaying a near source so it arrives in sync with a distant one (true
  synchronized coop) is not implemented.

- **No marginal-value cross-objective tie-break.** Objectives are
  consumed in score order; supply is drawn cheapest-source-first per
  objective. The plan called for picking the best (source, objective)
  pair globally at each step. Today's loop only does that across sources
  per objective. Should not matter much until multiple high-value
  defends and captures compete for the same supply.

## Design gaps to revisit

- **Capture deadline = `math.inf`** so all captures share urgency floor.
  Means scoring can't tell "we should grab this now or lose the race"
  from "this is a long-game expansion". Fix path: allocator computes
  per-source travel ETAs and either (a) feeds a refined deadline back
  into urgency, or (b) adds a "stale arrival" decay term in scoring.

- **No fleet-aware influence field**. `field.py` only counts planets.
  In-flight fleets (friendly and enemy) don't shift role labels even
  though a 200-ship enemy fleet inbound should make a midfield feel
  like a frontline. Add when `schedule.py` exposes per-target arrival
  totals.

- **Pressure objectives skipped**. Plan listed Pressure (sustained
  regional flow) as a fourth objective kind. Held off until allocator +
  schedule reveal whether persistent flow emerges from stacked Captures
  or genuinely needs its own primitive.

## Multipliers from main.py to evaluate against, not port

These compensated for main.py's source-first greedy loop. Only add them
back if self-play shows a specific gap the joint allocator cannot close
on its own:

- `counter_factor` — was used to over-weight pressuring planets that the
  enemy was also pressuring. Joint allocator may produce this emergently.
- `pressure_factor` — bias toward targets near other contested planets.
  Same.
- Role-bias multipliers on score (the `support` / `expander` /
  `defender` nudges). New role taxonomy is different in shape; old bias
  doesn't translate.
- `HOLD_MARGIN`, `HOLD_MAX_WAIT` — "wait for a better future capture"
  decision. Now expressed by urgency; revisit only if self-play shows
  greedy captures locking us in.

## Out of scope per the approved plan

These are not bugs or omissions — they're intentional deferrals:

- **Enemy modeling beyond observed inbound fleets** (no Markov models,
  no rollout). The `AgentMemory` object is the hook for this; not built
  now.
- **Tournament tuning**. Parity vs `main.py` first, polish later.
- **Touching `main.py` or `orbit_wars/`**. Both stay as reference
  oracles until `agent_v3` reaches parity.
