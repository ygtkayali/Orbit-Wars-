# Orbit Wars Local Analysis Report

- Agent: `main.py`
- Baseline: `old_top_agent.py`
- Seeds: `1273522696`, both sides, 2 scheduled game(s)
- Workers: `2`
- Output directory: `Reports/local_analysis_20260518_080429`

## Summary

- Result: `2W / 0L / 0D / 0E`, win% `100.0%`
- Avg game length: `176` turns
- Median game length: `176` turns

## Margin Metrics

- Ship delta @ turn 40: `+8`
- Ship delta @ turn 100: `+855`
- Ship delta @ turn 350: `+2143`
- Ship delta final: `+2143`
- Planet delta final: `+20`
- Accumulated advantage: `+61386`

## Side Split

- new=P0: `1W / 0L`, win% `100.0%`, final ship delta `+2308`
- new=P1: `1W / 0L`, win% `100.0%`, final ship delta `+1978`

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
