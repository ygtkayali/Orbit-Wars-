# Orbit Wars Improvement Pipeline Process

Status: [[status-active]]
Type: [[design-note]]
Tags: [[strategy]]
Related: [[Experiment Log]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Game Rules Reference]], [[../Archieved/Tasks/grounded-improvement-pipeline]]
Created: 2026-05-16
Last Reviewed: 2026-05-16
Priority: [[priority-high]]

---

## Subject

Five-stage grounded improvement loop for Orbit Wars agent development. Every agent change must trace from a documented hypothesis to a measured delta against the previous version. No implementation begins without a grounded hypothesis. No result is accepted without a comparison run.

---

## Stage 1 — IDEA

Write one sentence: what behavior to change and why.
Ground the hypothesis in a specific game rule or observed failure mode.
Check the Experiment Log for prior similar experiments — avoid re-running settled negatives.

Output: create an idea note in `docs/Idea Backlog/` with:
- `Type: [[idea-note]]`
- Tag: one of `[[state]]` `[[geometry]]` `[[analysis]]` `[[strategy]]` `[[execution]]`
- `Hypothesis` field: `"Change X because rule/observation Y predicts win% increase"`
- `Status: [[status-draft]]`

---

## Stage 2 — SNAPSHOT BASELINE

```bash
cp main.py old_top_agent.py
```

Commit:

```
chore: snapshot baseline before <idea-slug>
```

This makes the diff recoverable and ties the baseline to a specific idea.

---

## Stage 3 — IMPLEMENT

Make the bounded change in `orbit-wars/*.py` and regenerate `main.py`.
One hypothesis per experiment. No scope creep.

---

## Stage 4 — COMPARE

```bash
conda run --no-capture-output -n base python test_agent.py
```

Default: 100 games (50 seeds × 2 sides). Record win%, avg ship-delta.
Update the idea note with results and add a row to the Experiment Log (include Hypothesis field).

---

## Stage 5 — DISPOSITION

| Outcome | Action |
| --- | --- |
| win% improves | Promote idea note → `docs/Durable Notes/`. Set `Status: [[status-active]]`. |
| win% flat or drops | Set `Status: [[status-pending]]` (blocked). Optionally pivot: write a new hypothesis and return to Stage 1. |

Commit:

```
review: disposition <idea-slug> — promoted / blocked
```

---

## Idea Note Lifecycle

```
[[status-draft]]
  └─ (after compare, win% improves)  → [[status-active]]  + promote to Durable Notes
  └─ (after compare, no improvement) → [[status-pending]] (blocked) or pivot to new hypothesis
```

---

## Guardrails

- Never implement without a written hypothesis.
- Never record a result without a comparison run of at least 100 games.
- Never promote a note without updating the Experiment Log.
- The noise floor for "improvement" is a human judgment call — not encoded in the harness.
