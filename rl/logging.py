"""Per-turn / per-episode JSONL logging + credit-assignment diagnostics.

Kept dependency-free (stdlib json). The schema fields anticipate the credit
core (value, shaped reward, advantage) so dashboards can read the same stream
across phases; Phase-1 populates the subset it has (outcome, length, illegal,
launches, stop-rate, shaped reward).
"""
import json
import time


# canonical per-turn record keys (None when not yet available)
TURN_FIELDS = (
    "episode", "turn", "player", "seed", "opponent", "side",
    "n_launches", "stop", "illegal",
    "shaped_reward", "phi", "value", "advantage",
)

# canonical per-episode record keys
EPISODE_FIELDS = (
    "episode", "seed", "opponent", "outcome", "length", "illegal_total",
    "total_launches", "wall_seconds",
)


class JsonlLogger:
    """Append-only JSONL writer. Use as a context manager or call close()."""

    def __init__(self, path):
        self.path = path
        self._fh = open(path, "a", buffering=1) if path else None

    def write(self, kind, record):
        if self._fh is None:
            return
        row = {"kind": kind, "t": time.time(), **record}
        self._fh.write(json.dumps(row, default=float) + "\n")

    def turn(self, **record):
        self.write("turn", record)

    def episode(self, **record):
        self.write("episode", record)

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
