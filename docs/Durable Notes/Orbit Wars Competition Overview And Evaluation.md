# Orbit Wars Competition Overview And Evaluation

Status: [[status-active]]
Type: [[design-note]]
Related: [[Start A New Data Science Project]], [[Orbit Wars Submission And Monitoring Workflow]], [[Orbit Wars Agent Interface And Local Testing]]
Created: 16-05-2026
Last Reviewed: 16-05-2026
Priority: [[priority-high]]

---

## Subject

Orbit Wars is a Kaggle competition to create or train AI bots for a novel multi-agent game.

The game can run as 1v1 or 4-player free-for-all. Submitted agents compete against other submitted agents on a ladder.

## Decided From Competition Information

- Teams may submit up to 5 agents per day.
- The competition tracks the latest 2 submissions for final submissions.
- Every submitted bot can continue playing until the end of the competition.
- Newer bots play more frequently, giving faster feedback.
- The public leaderboard shows the team's best scoring bot, while the submissions page tracks all submissions.
- Each submission has a skill rating estimate modeled as `N(mu, sigma^2)`.
- New valid submissions initialize at `mu0 = 600`.
- A validation episode runs first, where the submission plays against copies of itself.
- Failed validation marks the submission as `Error`; logs can be downloaded.
- Rating updates depend on win, loss, or draw only. The score margin does not affect rating updates.
- Final submission lock starts on June 23, 2026.
- Games continue for approximately two weeks after the deadline, then the leaderboard is final.

## Evaluation Implications

- A valid, robust agent matters before aggressive strategy because failed validation cannot enter ladder play.
- Since score margin does not affect rating updates, strategy should prioritize winning probability over blowout margins.
- Because newer submissions get more games, submissions should be made when they provide useful feedback, not only when they feel final.
- The latest-2-submission final rule means the endgame submission cadence needs care near June 23, 2026.

## Open Questions

- What practical local threshold should justify using one of the 5 daily submissions?
- How much should local self-play matter versus ladder evidence?
- How should the final two tracked submissions be managed near the deadline?
