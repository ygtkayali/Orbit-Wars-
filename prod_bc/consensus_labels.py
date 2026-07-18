"""State-local consensus soft labels for the per-planet BC target head.

Premise (validated by prod_bc/diag_consensus.py): from boards like this one,
players concentrate their target choice well below the global mixture marginal,
and the sharpening comes from the STATE, not from filtering to strong players.

This module turns that into a per-candidate soft label. For a launched decision
it finds the k nearest decisions in standardized [glob | source-planet] state
space, then scores each of the current state's candidate targets by a Gaussian
kernel (in the 5-d edge space) against the neighbors' chosen edges. The result is
a distribution over the SAME candidate set the target head ranks -> "from boards
like this, players launch toward edges that look like this one." Optionally blended
with the one-hot recorded move so the actual expert pick is never lost.

Reused by both the Step-1a headroom gate (diag_headroom.py, lambda=0, ranking
only) and Step-1b label construction (lambda>0).
"""
import numpy as np
import torch

# edge feature dims: see prod_bc/arena_features._edges
E_ETA, E_DIST, E_REACH, E_NEED, E_CAP = 0, 1, 2, 3, 4


class ConsensusIndex:
    """kNN-in-state index over a train pool of launched decisions.

    state : [N, D] float  -- standardized internally ([glob | src-planet])
    edge  : [N, 5] float  -- the chosen edge vector of each pooled decision
    game  : [N]    int     -- for same-trajectory neighbor exclusion
    agent : [N]    int
    """

    def __init__(self, state, edge, game, agent):
        state = np.asarray(state, dtype=np.float32)
        self.mu = state.mean(0)
        self.sd = state.std(0) + 1e-6
        self.state_z = torch.from_numpy(((state - self.mu) / self.sd).astype(np.float32))
        self.edge = torch.from_numpy(np.asarray(edge, dtype=np.float32))
        self.game = np.asarray(game)
        self.agent = np.asarray(agent)

    def _z(self, state):
        return torch.from_numpy(((np.asarray(state, dtype=np.float32) - self.mu) / self.sd).astype(np.float32))

    def neighbors(self, q_state, q_game, q_agent, k, batch=128):
        """Indices [Q, k] of the nearest pool decisions to each query, excluding
        pool rows from the same (game, agent) trajectory as the query."""
        qz = self._z(q_state)
        Q = qz.shape[0]
        out = torch.empty((Q, k), dtype=torch.long)
        pg, pa = self.game, self.agent
        for i in range(0, Q, batch):
            d = torch.cdist(qz[i:i + batch], self.state_z)            # [b, N]
            same = ((pg[None, :] == q_game[i:i + batch][:, None]) &
                    (pa[None, :] == q_agent[i:i + batch][:, None]))
            d[torch.from_numpy(same)] = float("inf")
            out[i:i + batch] = torch.topk(d, min(k, d.shape[1]), largest=False).indices
        return out

    def consensus(self, nbr_idx, cand_edges, sigma):
        """Per-candidate consensus distribution [C] for one decision.

        nbr_idx    : [k]    pool indices (from .neighbors)
        cand_edges : [C, 5] edge vectors of this decision's candidate targets
        """
        ne = self.edge[nbr_idx]                                       # [k, 5]
        d2 = ((cand_edges[:, None, :] - ne[None, :, :]) ** 2).sum(-1)  # [C, k]
        w = torch.exp(-d2 / (2.0 * sigma * sigma)).sum(1)             # [C]
        s = w.sum()
        if s <= 0:
            return torch.full((cand_edges.shape[0],), 1.0 / cand_edges.shape[0])
        return w / s


def soft_label(consensus, onehot_pos, lam):
    """Blend consensus [C] with the one-hot recorded move at index onehot_pos."""
    soft = lam * consensus
    soft[onehot_pos] += (1.0 - lam)
    return soft / soft.sum()
