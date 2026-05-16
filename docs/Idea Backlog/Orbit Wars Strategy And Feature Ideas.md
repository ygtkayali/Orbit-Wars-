# Orbit Wars Strategy And Feature Ideas

Status: [[status-draft]]
Type: [[idea-note]]
Related: [[Current Feature Families]], [[Model Registry]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Initial strategy backlog for Orbit Wars bot behavior.

This is not a settled policy. It preserves candidate directions to test after a valid baseline exists.

## Baseline Idea

Start with a nearest-capturable-planet agent:

- Parse owned planets and non-owned targets.
- For each owned planet, choose a target.
- Send enough ships to exceed the target garrison.
- Return no move when no safe or affordable target exists.

Weaknesses to fix:

- It may shoot through the sun.
- It ignores moving planets and comets.
- It ignores enemy fleets and defense.
- It can over-spend home planet ships.
- It may chase low-value targets.

## Candidate Heuristic Families

| Idea | Mechanism | Status |
| --- | --- | --- |
| Production-weighted target value | Prefer high-production planets when capture cost and travel risk are acceptable. | proposed |
| Sun-safe launch filter | Reject headings whose travel segment crosses the sun radius. | proposed |
| Moving-target intercept | Predict orbiting planet or comet position at arrival time. | proposed |
| Ship reserve rule | Keep a minimum garrison on important owned planets. | proposed |
| Incoming threat detector | Estimate enemy fleets likely to hit owned planets and reinforce if needed. | proposed |
| Comet TTL value | Capture comets only when remaining path lifetime justifies cost. | proposed |
| Endgame launch guard | Avoid launching ships that cannot improve final owned ship total before turn 500. | proposed |
| Multi-launch coordination | Prevent multiple owned planets from over-targeting the same low-value planet. | proposed |

## Candidate Metrics For Local Analysis

- Win/loss/draw against fixed opponents.
- Final ship total.
- Owned production by turn.
- Number of planets controlled over time.
- Ships lost to sun collisions.
- Ships lost out of bounds.
- Capture success rate.
- Average idle ships on owned planets.
- Timeout or exception count.

## Decided Constraints

- Official rating ignores score margin, so local metrics should not overfit to blowout wins.
- The first priority is a valid baseline that passes local and Kaggle validation.
- More complex policies must stay under the one-second action timeout.

## Open Questions

- Should the first strong policy optimize 1v1 only or handle 4-player FFA from the start?
- Is short-horizon simulation worth the timeout risk?
- Can replay-derived tuning be used safely and within competition rules?
- What local opponent set is good enough for early iteration?
