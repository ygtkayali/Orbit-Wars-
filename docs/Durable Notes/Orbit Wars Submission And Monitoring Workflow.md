# Orbit Wars Submission And Monitoring Workflow

Status: [[status-active]]
Type: [[feature-subject-note]]
Tags: [[execution]]
Related: [[Orbit Wars Competition Overview And Evaluation]], [[Orbit Wars Agent Interface And Local Testing]], [[Orbit Wars Local Comparison Harness]], [[Orbit Wars Current Best Agent Baseline]], [[Experiment Log]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Kaggle CLI workflow for submitting, monitoring, and debugging Orbit Wars agents.

This note is the durable operating reference for moving from a locally validated agent to Kaggle validation and ladder evidence.

## CLI Setup

Install:

```bash
pip install kaggle
```

Auth options:

- Recommended token file: `~/.kaggle/access_token` with mode `600`.
- Browser flow: `kaggle auth login`.
- Environment variable: `KAGGLE_API_TOKEN`.

Verify competition access:

```bash
kaggle competitions list -s "orbit wars"
kaggle competitions list --group entered
```

The competition rules must be accepted on the Kaggle website before submission.

## Competition Commands

Competition discovery:

```bash
kaggle competitions pages orbit-wars
kaggle competitions pages orbit-wars --content
```

Download competition data:

```bash
kaggle competitions download orbit-wars -p orbit-wars-data
```

Submit a single-file agent:

```bash
kaggle competitions submit orbit-wars -f main.py -m "Nearest planet sniper v1"
```

Submit a multi-file agent:

```bash
tar -czf submission.tar.gz main.py helper.py model_weights.pkl
kaggle competitions submit orbit-wars -f submission.tar.gz -m "Multi-file agent v1"
```

Check submissions:

```bash
kaggle competitions submissions orbit-wars
```

List episodes:

```bash
kaggle competitions episodes <SUBMISSION_ID>
kaggle competitions episodes <SUBMISSION_ID> -v
```

Download replay:

```bash
kaggle competitions replay <EPISODE_ID>
kaggle competitions replay <EPISODE_ID> -p ./replays
```

Download logs:

```bash
kaggle competitions logs <EPISODE_ID> 0
kaggle competitions logs <EPISODE_ID> 1 -p ./logs
```

Leaderboard:

```bash
kaggle competitions leaderboard orbit-wars -s
```

## Submission Gate

Before using a daily submission:

- Local import succeeds.
- Local episode completes.
- Current improvement-pipeline comparison has been reviewed when the submission follows a strategy change.
- Agent returns valid move lists only.
- No obvious timeout risk under `actTimeout=1`.
- Submission message records the policy change.

After submission:

- Check validation status.
- If validation fails, download logs before changing strategy.
- If validation passes, wait for episodes, then download representative replays.
- Record submission id, message, local check result, ladder evidence, and follow-up in [[Experiment Log]] or a focused analysis note.

## Relationship To Local Comparison

Local comparison and Kaggle submission answer different questions.

Local comparison:
- checks whether a new agent version beats the saved baseline under controlled seeds,
- uses [[Orbit Wars Local Comparison Harness]],
- supports improvement-pipeline disposition.

Kaggle validation and ladder monitoring:
- checks whether the submitted artifact is accepted and competitive in the live environment,
- surfaces validation errors, logs, replays, and public ranking feedback,
- should not replace controlled local comparison for deciding whether an experiment improved the previous version.

## Constraints

- Do not submit an agent just because documentation changed.
- Do not treat a successful Kaggle validation episode as proof of strategic improvement.
- Do not change strategy before downloading logs from a failed validation.
- Preserve submission ids and replay/log identifiers needed to retrieve evidence later.
- Be careful near the final latest-2-submission rule described in [[Orbit Wars Competition Overview And Evaluation]].

## Open Questions

- Where should the project keep a structured submission log if [[Experiment Log]] becomes too dense?
- What minimum local result justifies a Kaggle submission?
- How should final latest-2 submissions be managed before June 23, 2026?
- Should replay and log folders be standardized before the next live submission?
