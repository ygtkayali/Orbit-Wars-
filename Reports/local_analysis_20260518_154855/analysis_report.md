# Orbit Wars Local Analysis Report

- Agent: `main.py`
- Baseline: `old_top_agent.py`
- Seeds: `11`, new=P0, 1 scheduled game(s)
- Workers: `1`
- Output directory: `Reports/local_analysis_20260518_154855`

## Summary

- Result: `0W / 1L / 0D / 0E`, win% `0.0%`
- Avg game length: `343` turns
- Median game length: `343` turns

## Margin Metrics

- Ship delta @ turn 40: `+45`
- Ship delta @ turn 100: `+36`
- Ship delta @ turn 350: `-3003`
- Ship delta final: `-3003`
- Planet delta final: `-29`
- Accumulated advantage: `-108335`

## Side Split

- new=P0: `0W / 1L`, win% `0.0%`, final ship delta `-3003`
- new=P1: `0W / 0L`, win% `0.0%`, final ship delta `+0`

## Loss Analysis

- Losses behind at turn 100: `0`
- Losses ahead at turn 100 then lost: `1`
- Losses ahead at turn 350 then lost: `0`
- Losses ended before turn 350: `1`
- Long losses reaching turn 350+: `0`

## Worst Losses

- seed `11` new=P0: final `-3003`, turn100 `+36`, turn350 `-3003`, turns `343`, replay `Reports/local_analysis_20260518_154855/replays/seed0011_newP0.json`, parsed `Reports/local_analysis_20260518_154855/parsed_reports/seed0011_newP0.md`

## Collapse Candidates

- seed `11` new=P0: turn100 `+36`, turn350 `-3003`, final `-3003`, replay `Reports/local_analysis_20260518_154855/replays/seed0011_newP0.json`, parsed `Reports/local_analysis_20260518_154855/parsed_reports/seed0011_newP0.md`

## Interpretation

- Early game is roughly stable, but losses accumulate in midgame before turn 350.
- Replays and parsed reports are saved for every clean game.
