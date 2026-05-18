# Grounded Improvement Pipeline and Comparison Test Harness

- Type: task-archive-summary
- Status: closed
- Task ID: grounded-improvement-pipeline
- Date: 2026-05-16

## Original Intent

Replace the ad-hoc local testing approach with a grounded improvement loop and a deterministic comparison harness. Each agent change should trace from a documented hypothesis to a measured delta against the previous baseline.

## Work Done

- Rewrote `test_agent.py` around a single comparison suite.
- Added deterministic seed selection with `--n N`, using `range(N)` and both player sides.
- Added `--baseline` for selecting the baseline agent file.
- Added the `Hypothesis` column to the Experiment Log table.
- Created and promoted the Orbit Wars improvement pipeline process note.

## Important Decisions

- The baseline snapshot pattern is `old_top_agent.py`.
- Harness runs are comparison-only: no random opponent suite, no self-play suite, and no new-vs-new suite.
- The harness reports win rate and average ship delta but does not encode an automatic pass/fail threshold.
- The noise floor for improvement remains a human judgment call.

## Final Files

- `test_agent.py`
- `docs/Idea Backlog/Experiment Log.md`
- `docs/Durable Notes/Orbit Wars Improvement Pipeline Process.md`
- `docs/In-flight/grounded-improvement-pipeline.md`
- `docs/In-flight/grounded-improvement-pipeline-report.md`

## Verification

- `python3 -m py_compile test_agent.py`
- `conda run --no-capture-output -n base python test_agent.py --baseline old_top_agent.py --n 3`

The runtime check completed 6 games and printed `4W / 2L / 0D / 0E  win%=66.7%  avg ship-delta=+1525`.

## Reusable Pattern

For each future agent experiment: write a hypothesis, snapshot the current baseline, make one bounded change, run the comparison harness, record the result, and decide whether to promote or block the idea.

## Remaining Risk Or Follow-up

- The 100-game default is directional, not statistically authoritative.
- A later task can add parallel execution if comparison runs become too slow.
