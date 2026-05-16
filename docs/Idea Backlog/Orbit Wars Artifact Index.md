# Orbit Wars Artifact Index

Status: [[status-draft]]
Type: [[idea-note]]
Related: [[Experiment Log]], [[Orbit Wars Submission And Monitoring Workflow]], [[Data Inventory]], [[Data Validation Notes]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-mid]]

---

## Subject

Proposed index for Orbit Wars local and Kaggle artifacts once implementation starts producing files.

## Artifact Types

| Artifact | Proposed Location | Source | Purpose | Status |
| --- | --- | --- | --- | --- |
| Agent file | `orbit-wars/main.py` | competition starter / local implementation | Current baseline source; must be packaged as root `main.py` for Kaggle submission | exists_unverified |
| Submission archive | `submission.tar.gz` or versioned archive | local packaging | Multi-file Kaggle submission | proposed |
| Local run summary | unclear | local tests | Compare policy changes across fixed seeds | proposed |
| Replay JSON | `replays/` | Kaggle CLI replay command | Inspect ladder games and failures | proposed |
| Agent logs | `logs/` | Kaggle CLI logs command | Debug validation or ladder behavior | proposed |
| Submission log | unclear | manual or script output | Track submission id, message, validation result, and ladder evidence | proposed |

## Indexing Rules

Proposed:

- Keep raw replay/log files out of durable notes.
- Store durable interpretation in [[Experiment Log]] or a focused analysis note.
- Record enough identifiers to retrieve Kaggle evidence again: submission id, episode id, agent index, date, and submission message.

## Open Questions

- Should artifacts live at repo root or under a dedicated `artifacts/` folder?
- Should generated replay/log folders be gitignored?
- Should submission archives be retained locally or rebuilt from source?
