# Orbit Wars Local Analysis Report

- Agent: `main.py`
- Baseline: `old_top_agent.py`
- Seeds: `3`, new=P0, 1 scheduled game(s)
- Workers: `1`
- Output directory: `Reports/local_analysis_20260518_092715`

## Summary

- Result: `1W / 0L / 0D / 0E`, win% `100.0%`
- Avg game length: `499` turns
- Median game length: `499` turns

## Margin Metrics

- Ship delta @ turn 40: `+55`
- Ship delta @ turn 100: `+1752`
- Ship delta @ turn 350: `+22636`
- Ship delta final: `+35152`
- Planet delta final: `+24`
- Accumulated advantage: `+7394123`

## Side Split

- new=P0: `1W / 0L`, win% `100.0%`, final ship delta `+35152`
- new=P1: `0W / 0L`, win% `0.0%`, final ship delta `+0`

## Loss Analysis

- Losses behind at turn 100: `0`
- Losses ahead at turn 100 then lost: `0`
- Losses ahead at turn 350 then lost: `0`
- Losses ended before turn 350: `0`
- Long losses reaching turn 350+: `0`

## Worst Losses

- None.

## Collapse Candidates

- No losses had a positive turn-100 or turn-350 ship delta.

## Interpretation

- Aggregate margins are positive by turn 350 and at final; inspect losses for tactical collapse cases.
- Replays are saved for every clean game so individual losses can be parsed with `orbit-wars/episode_parser.py`.
