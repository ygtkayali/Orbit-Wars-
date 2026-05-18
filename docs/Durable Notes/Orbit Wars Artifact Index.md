# Orbit Wars Artifact Index

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[execution]], [[analysis]]
Related: [[Orbit Wars Data Inventory]], [[Orbit Wars Data Validation Notes]], [[Orbit Wars Local Comparison Harness]], [[Orbit Wars Submission And Monitoring Workflow]], [[Experiment Log]], [[Orbit Wars Current Best Agent Baseline]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-mid]]

---

## Subject

Current index for Orbit Wars local and Kaggle artifacts.

This note tracks artifact types, known paths, and unresolved storage conventions. It should point to artifacts and evidence surfaces without becoming raw replay or log storage.

## Existing Artifacts

| Artifact | Current Location | Source | Purpose | Status |
| --- | --- | --- | --- | --- |
| Current agent file | `main.py` | current best implementation | Root-level agent artifact used as the current improvement-pipeline baseline. | exists |
| Previous top-agent snapshot | `old_top_agent.py` | baseline snapshot | Default baseline for `test_agent.py` comparisons. | exists |
| Local comparison harness | `test_agent.py` | local implementation | Runs `main.py` against `old_top_agent.py` across fixed seeds and both sides. | exists |
| Layered source package | `orbit-wars/*.py` | local implementation | Modular source files related to the agent layers. Source-of-truth status is still unclear relative to root `main.py`. | exists_unresolved |
| Replays folder | `Replays/` | local/Kaggle evidence area | Candidate storage for downloaded replay files. | exists_unresolved |

## Proposed Or Future Artifacts

| Artifact | Proposed Location | Source | Purpose | Status |
| --- | --- | --- | --- | --- |
| Submission archive | `submission.tar.gz` or versioned archive | local packaging | Multi-file Kaggle submission when root `main.py` is not enough. | proposed |
| Local run summary | unclear | local comparison harness | Persist compare results across fixed seeds. | proposed |
| Replay JSON | `replays/` or `Replays/` | Kaggle CLI replay command | Inspect ladder games and failures. | proposed |
| Agent logs | `logs/` | Kaggle CLI logs command | Debug validation or ladder behavior. | proposed |
| Submission log | unclear | manual or script output | Track submission id, message, validation result, ladder evidence, and follow-up. | proposed |

## Indexing Rules

Decided:
- Keep raw replay/log files out of durable notes.
- Store durable interpretation in [[Experiment Log]] or a focused analysis note.
- Record enough identifiers to retrieve Kaggle evidence again: submission id, episode id, agent index, date, and submission message.
- Use [[Orbit Wars Local Comparison Harness]] as the current local comparison surface.

Proposed:
- Persist local comparison summaries as structured files once repeated experiments begin.
- Standardize replay and log folders before relying on Kaggle episode evidence.

Unclear:
- Whether generated replay/log folders should be committed, ignored, or archived externally.
- Whether submission archives should be retained locally or rebuilt from source.
- Whether root `main.py` or modular `orbit-wars/*.py` is the long-term source of truth.

## Relationship To Durable Notes

- [[Orbit Wars Current Best Agent Baseline]] defines which agent artifact is current best.
- [[Orbit Wars Local Comparison Harness]] defines how local comparisons are run.
- [[Experiment Log]] records summarized results and dispositions.
- [[Orbit Wars Submission And Monitoring Workflow]] records Kaggle commands and submission evidence flow.
- [[Orbit Wars Data Inventory]] records data sources and grains.

## Open Questions

- Should artifacts live at repo root or under a dedicated `artifacts/` folder?
- Should generated replay/log folders be gitignored?
- Should `Replays/` be normalized to `replays/`?
- Should submission archives be retained locally or rebuilt from source?
- Should comparison summaries become durable files, or should only summarized rows enter [[Experiment Log]]?
