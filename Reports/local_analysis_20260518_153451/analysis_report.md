# Orbit Wars Local Analysis Report

- Agent: `main.py`
- Baseline: `old_top_agent.py`
- Seeds: `0`, new=P0, 1 scheduled game(s)
- Workers: `1`
- Output directory: `Reports/local_analysis_20260518_153451`

## Summary

- Result: `0W / 1L / 0D / 0E`, win% `0.0%`
- Avg game length: `206` turns
- Median game length: `206` turns

## Margin Metrics

- Ship delta @ turn 40: `-19`
- Ship delta @ turn 100: `+9`
- Ship delta @ turn 350: `-1710`
- Ship delta final: `-1710`
- Planet delta final: `-22`
- Accumulated advantage: `-53421`

## Side Split

- new=P0: `0W / 1L`, win% `0.0%`, final ship delta `-1710`
- new=P1: `0W / 0L`, win% `0.0%`, final ship delta `+0`

## Loss Analysis

- Losses behind at turn 100: `0`
- Losses ahead at turn 100 then lost: `1`
- Losses ahead at turn 350 then lost: `0`
- Losses ended before turn 350: `1`
- Long losses reaching turn 350+: `0`

## Worst Losses

- seed `0` new=P0: final `-1710`, turn100 `+9`, turn350 `-1710`, turns `206`, replay `Reports/local_analysis_20260518_153451/replays/seed0000_newP0.json`, parsed `Reports/local_analysis_20260518_153451/parsed_reports/seed0000_newP0.md`

## Collapse Candidates

- seed `0` new=P0: turn100 `+9`, turn350 `-1710`, final `-1710`, replay `Reports/local_analysis_20260518_153451/replays/seed0000_newP0.json`, parsed `Reports/local_analysis_20260518_153451/parsed_reports/seed0000_newP0.md`

## Interpretation

- Early game is roughly stable, but losses accumulate in midgame before turn 350.
- Replays and parsed reports are saved for every clean game.
