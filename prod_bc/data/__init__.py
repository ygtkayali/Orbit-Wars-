"""prod_bc — supervised imitation reranker.

Clone the #1 competition agent (Jake Will) *on top of* production_high's
candidate generator: production_high proposes the [C] launch candidates every
turn, and a per-candidate residual (the prod_rl ``ResidualScorer``) is trained
*supervised* to pick the candidate Jake fired, instead of production_high's
own argmax. Because the scripted planner always proposes legal candidates the
reranker can never freeze (the covariate-shift death-spiral that killed the
full-policy BC), and it learns toward a stronger teacher than the self-play
PPO residual ever could.

Ceiling = production_high candidate coverage. Jake's targeting is 98%
expressible as (source->target) edges (action-inversion gate); his exact
ship-counts are not (5.5% bucket coverage), so this clones *where* he attacks,
keeping production_high's sizing.

prod_rl and archive/rl are imported, never modified.
"""
