# Orbit Wars Local Analysis Report

- Agent: `main.py`
- Baseline: `old_top_agent.py`
- Seeds: `3`, new=P0, 1 scheduled game(s)
- Workers: `1`
- Output directory: `Reports/local_analysis_20260518_105013`

## Summary

- Result: `0W / 1L / 0D / 0E`, win% `0.0%`
- Avg game length: `153` turns
- Median game length: `153` turns

## Margin Metrics

- Ship delta @ turn 40: `-110`
- Ship delta @ turn 100: `-531`
- Ship delta @ turn 350: `-3125`
- Ship delta final: `-3125`
- Planet delta final: `-29`
- Accumulated advantage: `-95983`

## Side Split

- new=P0: `0W / 1L`, win% `0.0%`, final ship delta `-3125`
- new=P1: `0W / 0L`, win% `0.0%`, final ship delta `+0`

## Loss Analysis

- Losses behind at turn 100: `1`
- Losses ahead at turn 100 then lost: `0`
- Losses ahead at turn 350 then lost: `0`
- Losses ended before turn 350: `1`
- Long losses reaching turn 350+: `0`

## Worst Losses

- seed `3` new=P0: final `-3125`, turn100 `-531`, turn350 `-3125`, turns `153`, replay `Reports/local_analysis_20260518_105013/replays/seed0003_newP0.json`, parsed `Reports/local_analysis_20260518_105013/parsed_reports/seed0003_newP0.md`

## Collapse Candidates

- No losses had a positive turn-100 or turn-350 ship delta.

## Interpretation

- Aggregate margins are negative before turn 350; prioritize early/mid stability before late finishing.
- Replays and parsed reports are saved for every clean game.
