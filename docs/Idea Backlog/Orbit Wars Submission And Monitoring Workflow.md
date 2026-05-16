# Orbit Wars Submission And Monitoring Workflow

Status: [[status-draft]]
Type: [[idea-note]]
Related: [[Orbit Wars Competition Overview And Evaluation]], [[Orbit Wars Agent Interface And Local Testing]], [[Data Validation Notes]], [[Experiment Log]], [[Orbit Wars Artifact Index]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Kaggle CLI workflow for submitting, monitoring, and debugging Orbit Wars agents.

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

## Proposed Submission Gate

Before using a daily submission:

- Local import succeeds.
- Local episode against `random` completes.
- Agent returns valid move lists only.
- No obvious timeout risk under `actTimeout=1`.
- Submission message records the policy change.

After submission:

- Check validation status.
- If validation fails, download logs before changing strategy.
- If validation passes, wait for episodes, then download representative replays.
- Record submission id, message, local check result, ladder evidence, and follow-up.

## Open Questions

- Where should the project keep the submission log?
- What minimum local result justifies a Kaggle submission?
- How should final latest-2 submissions be managed before June 23, 2026?
