# Scoring Wait/ROI Fix Packet

- Type: task-packet
- Status: approval_pending
- Task ID: scoring-wait-roi-fix
- Task Status: planned
- Related to: `docs/In-flight/scoring-wait-roi-diagnostic-report.md`
- Revision: v1
- Created: 2026-05-24

## Objective

Fix the scoring/wait regression where sources repeatedly idle for higher-scoring unaffordable targets instead of taking viable captures now.

The immediate goal is to restore early expansion tempo without rewriting the whole scorer, while adding enough trace visibility to diagnose whether remaining failures are scoring, wait gating, coop discovery, or stage routing.

## Scope

Implement one narrow behavioral change:

- separate raw target score from wait decision score;
- make immediate actionable captures the default when a wait candidate only wins by raw production value;
- keep wait behavior only when it is clearly better after explicit idle-turn opportunity cost;
- ensure wait candidates do not suppress coop candidate discovery;
- add trace fields that expose raw score vs decision score and candidate kind.

## Non-goals

- Do not rewrite `capture_metrics(...)`.
- Do not replace the full scoring algorithm with `target_roi(...)` in this packet.
- Do not tune broad constants like all production exponents, stage thresholds, posture thresholds, or buffering multipliers unless a tiny local constant is required for the wait gate.
- Do not refactor stage routing.
- Do not change execution semantics or fleet movement.
- Do not touch submission packaging.

## Relevant Context

Read first:

- `docs/In-flight/scoring-wait-roi-diagnostic-report.md`
- `main_agent/scoring.py`
- `main_agent/planning/assignments.py`
- `main_agent/planning/capture.py`
- `main_agent/constants.py`

Trace evidence:

- `trace1.txt`
- `trace2.txt`
- `trace3.txt`

Useful prior behavior anchor:

- `old_top_agent.py` may be used only as a benchmark comparison target, not as a source for broad copy/paste.

## Allowed Implementation Area

Editable:

- `main_agent/planning/assignments.py`
- `main_agent/scoring.py`
- `main_agent/constants.py`
- focused tests or helper diagnostics if already present in the repo's test style
- trace/report artifact only if needed to record implementation output

Read-only unless the implementer finds a direct blocker and escalates:

- `main_agent/planning/capture.py`
- `main_agent/planning/stages.py`
- `main_agent/planning/strike_group.py`
- `main_agent/buffering.py`
- `old_top_agent.py`
- `test_agent.py`
- `trace1.txt`, `trace2.txt`, `trace3.txt`

Discovery beyond these files should stay minimal and must be tied to verification or a direct import/test failure.

## Constraints

- Preserve the current capture metric layer as the source of `needed`, `wait_turns`, `travel_turns`, `affordable_now`, and `attainable_solo`.
- Preserve planner-owned buffering. Do not move buffering back into execution.
- Keep the fix benchmark-sensitive and reversible: prefer one bounded wait-gate helper over broad scoring rewrites.
- Do not treat a passing unit test as proof of behavior success; run at least one harness comparison or smoke benchmark if feasible.
- Preserve unrelated user changes in the dirty worktree.
- If benchmark results are bad, report them; do not self-revert unless explicitly asked.

## Acceptance Criteria

Behavioral:

- A source does not choose `WAIT` over an actionable target solely because the waited target has a higher raw production score.
- `WAIT` can still occur when no actionable target exists, or when the wait candidate beats the action candidate after an explicit wait decision penalty and threshold.
- Coop candidate collection still happens for unaffordable high-value targets even when a wait candidate exists.
- Early turn 0 should not idle if any legal capture is available, unless the implemented trace shows a deliberate accepted exception.

Trace:

- FIRE/WAIT trace lines include enough information to distinguish:
  - raw score;
  - decision score;
  - wait penalty or wait margin;
  - best actionable candidate;
  - best wait candidate.
- A future trace can classify each candidate as `actionable`, `wait`, `coop`, or `reject` without rereading scoring code.

Regression guard:

- The known trace pattern `reason=wait_score_gt_action` should either disappear or become explicitly justified by a penalized decision score, not raw score.
- The first launch should not be delayed for several turns on maps like `trace3.txt` when a legal capture exists.

## Verification Expectations

Minimum checks:

- `python3 -m py_compile main_agent/scoring.py main_agent/planning/assignments.py main_agent/constants.py`
- `git diff --check -- main_agent/scoring.py main_agent/planning/assignments.py main_agent/constants.py`

Behavior checks:

- Run the smallest available `test_agent.py` comparison against `old_top_agent.py` if the local harness is usable.
- If a full harness is too slow, run a short smoke episode that generates a trace and inspect the first 30 turns for:
  - no repeated early raw-score-only waiting over action;
  - captures still firing;
  - no obvious send inflation or executor errors.

Recommended focused check:

- Add or run a small deterministic unit-style test around assignment decision selection if the repo has a suitable pattern. The test should construct or mock candidates such that:
  - waited raw score > actionable raw score;
  - waited penalized decision score <= actionable decision score;
  - expected result is FIRE, not WAIT.

## Risks / Open Questions

- The exact wait penalty constant is proposed, not settled. Start conservative and expose it in trace.
- Too harsh a wait penalty could lose genuinely valuable high-production neutral timing. Benchmark result should decide.
- Coop behavior may still underperform after wait suppression is fixed; that should become a separate packet if traces still show frequent `no viable strike group`.
- Stage labels are non-monotonic; this packet should not try to solve that unless it blocks interpreting the new trace.

## Assumptions

- The primary regression is the assignment decision layer, not the capture sizing layer.
- `target_roi(...)` is not part of the active path and should not be promoted wholesale in the first fix.
- A small wait decision score helper is enough to test the hypothesis.
- Existing trace files are diagnostic samples, not golden expected outputs.

## Proposed Implementation Steps

1. Add a local helper for wait decision scoring.

   Suggested location: `main_agent/planning/assignments.py` unless the helper becomes generally useful enough to belong in `scoring.py`.

   Shape:

   ```python
   def _wait_decision_score(raw_score, metrics, stage):
       ...
   ```

   It should penalize `metrics.wait_turns` directly. A simple first version can use:

   ```python
   raw_score / (1.0 + WAIT_OPPORTUNITY_COST * metrics.wait_turns)
   ```

2. Add one small constant or stage-specific constants.

   Suggested names:

   - `WAIT_OPPORTUNITY_COST_EARLY`
   - `WAIT_OPPORTUNITY_COST_MID`
   - `WAIT_OPPORTUNITY_COST_LATE`
   - optional `WAIT_SCORE_MARGIN`

   Start with early stricter than mid/late. The exact values are proposed and should be trace-visible.

3. In `_solo_pass(...)`, track `best_wait_decision_score` separately from raw `score`.

   Do not compare `best_wait[1] > best_action[1]` directly.

4. Choose WAIT only when:

   - no actionable target exists; or
   - the penalized wait decision score beats the actionable score by an explicit margin; and
   - wait is within stage limit; and
   - the stage/turn gate allows waiting.

   Proposed early special case: if `gs.turn == 0` and an actionable target exists, prefer FIRE.

5. Decouple coop candidate collection from wait selection.

   While scanning candidates, collect unaffordable high-value targets for coop consideration even if `best_wait` is set.

6. Expand trace output.

   For WAIT and FIRE decisions, print:

   - raw wait score;
   - wait decision score;
   - action score;
   - wait penalty/margin;
   - candidate kind/reason.

7. Run syntax checks, then behavior checks.

8. Report benchmark/trace result without self-reverting.

## Confidence Assessment

Confidence: medium-high.

The root cause is well supported by code and trace evidence: raw waited scores are directly beating actionable scores. The remaining uncertainty is tuning the wait penalty without suppressing useful high-production waits.

## Approval Status

Status: approval_pending.

Implementation should not begin until this packet revision is explicitly approved.
