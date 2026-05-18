# Orbit Wars Local Analysis Report

- Agent: `main.py`
- Baseline: `old_top_agent.py`
- Seeds: `22`, new=P0, 1 scheduled game(s)
- Workers: `1`
- Output directory: `Reports/local_analysis_20260518_161621`

## Summary

- Result: `0W / 1L / 0D / 0E`, win% `0.0%`
- Avg game length: `236` turns
- Median game length: `236` turns

## Margin Metrics

- Ship delta @ turn 40: `-21`
- Ship delta @ turn 100: `-65`
- Ship delta @ turn 350: `-1952`
- Ship delta final: `-1952`
- Planet delta final: `-24`
- Accumulated advantage: `-75908`

## Side Split

- new=P0: `0W / 1L`, win% `0.0%`, final ship delta `-1952`
- new=P1: `0W / 0L`, win% `0.0%`, final ship delta `+0`

## Loss Analysis

- Losses behind at turn 100: `1`
- Losses ahead at turn 100 then lost: `0`
- Losses ahead at turn 350 then lost: `0`
- Losses ended before turn 350: `1`
- Long losses reaching turn 350+: `0`

## Worst Losses

- seed `22` new=P0: final `-1952`, turn100 `-65`, turn350 `-1952`, turns `236`, replay `Reports/local_analysis_20260518_161621/replays/seed0022_newP0.json`, parsed `Reports/local_analysis_20260518_161621/parsed_reports/seed0022_newP0.md`

## Collapse Candidates

- No losses had a positive turn-100 or turn-350 ship delta.

## Interpretation

- Aggregate margins are negative before turn 350; prioritize early/mid stability before late finishing.
- Replays and parsed reports are saved for every clean game.
