# Current Feature Families

Status: [[status-draft]]
Parent: [[../Main Hubs/Features Hub]]
Related: [[Orbit Wars Strategy And Feature Ideas]], [[Orbit Wars Game Rules Reference]], [[Orbit Wars Agent Interface And Local Testing]], [[Model Registry]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Scope: Candidate Orbit Wars state features, policy heuristics, and later promoted bot feature families.

## Summary

Use this note as the durable feature-family inventory.

It should distinguish:
- baseline anchor features;
- promoted durable feature families;
- mutable experimental features;
- rejected or retired feature directions;
- pending refreshes or composition tests.

New feature ideas should start in [[Feature Hypothesis Queue]]. During hypothesis testing, code changes should be restricted to the mutable experimental family unless a packet explicitly approves promotion into one of the durable families listed here.

## Baseline Anchor

- Current baseline family: Competition-provided Nearest Planet Sniper in `orbit-wars/main.py`.
- Feature count: Minimal handcrafted policy inputs: owned planets, non-owned planets, Euclidean distance, target garrison, and launch angle.
- Validation strategy: Seeded local games against `random`, self-play validation, and later fixed baseline opponents.
- Target treatment: Not a static target; evaluate policy by episode outcome and behavior diagnostics.
- Primary metric: Local win rate or reward against fixed opponents; official ladder rating after submission.
- Latest artifact: `orbit-wars/main.py`; local smoke tested against `random`.

## Durable Feature Families

| Family | Purpose | Feature Count | Latest Result | Status | Notes |
| --- | --- | ---: | --- | --- | --- |
| Planet value scoring | Rank neutral/enemy planets by production, ships required, travel risk, and distance | unclear | none | proposed | Should account for moving orbiting planets before launch. |
| Fleet travel and collision safety | Estimate arrival, sun collision risk, and target interception by moving bodies | unclear | none | proposed | Central sun destroys fleets whose path crosses radius 10. |
| Comet exploitation | Decide when temporary comet planets are worth capturing or launching from | unclear | none | proposed | Comets spawn at steps 50, 150, 250, 350, and 450 and can leave with garrisoned ships. |
| Threat and defense | Detect enemy inbound fleets and reinforce or evacuate planets | unclear | none | proposed | Needs combat grouping logic for multi-fleet arrivals. |
| Economy timing | Balance production growth, garrison safety, and aggressive launches | unclear | none | proposed | Production happens after launches each turn. |
| Endgame scoring | Maximize final total ships on planets plus fleets near turn 500 | unclear | none | proposed | Score margin does not affect rating, but local reward does decide game outcome. |

## Experimental Family

- Current hypothesis card: [[Orbit Wars Strategy And Feature Ideas]]
- Candidate features: capture value score, travel-time estimate, sun-safe shot filter, incoming-threat estimate, comet TTL/value, endgame launch guard.
- Allowed implementation surface: Unclear until code layout exists. Keep early experiments in the agent policy surface, not broad architecture.
- Current state: Baseline source exists and passes initial local smoke tests.

## Rejected Or Retired Directions

| Direction | Reason | Evidence | Follow-up |
| --- | --- | --- | --- |
| None yet | Not applicable | none | none |

## Carry-Forward Guidance

- Use the smoke-tested baseline as the initial comparison anchor before complex planning or learning.
- Prefer deterministic heuristics and local seeded comparisons for the first iteration.
- Promote only behavior that improves validation against fixed local opponents or resolves a concrete failure mode.

## Open Decisions

- Whether to pursue pure heuristics, search/planning, learned policy components, or a hybrid is not decided.
- Local experiment artifact format is not decided.
