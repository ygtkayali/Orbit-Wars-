"""Action masking. INVARIANT: any launch the policy *emits* compiles to an
engine-legal move -- source owned by me, 0 < send <= available, and a valid
`aim_angle` exists. The masked-random validation (Phase 1 gate 1) relies on
this: zero DROPPED-by-illegality over thousands of games.

Throughput design: `aim_angle` (collision-safe angle search via first_hit_turn)
is the expensive deterministic path (E3). Computing it for every (source,
target, send) pair every autoregressive step is ~30x too slow. So the *masks*
are cheap (availability + affordability only) and the costly `aim_angle` check
is deferred to `confirm()`, which runs lazily ONLY for a sampled launch and is
cached per (source, target, send). A launch is emitted only after confirm()
succeeds -> the same `aim_angle` the compiler uses succeeds too -> no drops.

Masks are rebuilt each autoregressive step because `committed` (this-turn ship
commitments per source) changes after every launch.
"""
import math

from .geometry import intercept_travel_turns, aim_angle, PosCache

from . import config

N_AMOUNT_BUCKETS = config.N_AMOUNT_BUCKETS


def capture_need_from_eta(gs, source, target, eta):
    """capture_need given a precomputed arrival `eta` -- lets a caller that already
    solved `intercept_travel_turns(max(1,int(source.ships)), source->target)` reuse
    it instead of recomputing the identical solve. Bit-identical to capture_need's
    body (same growth formula); `eta` is ignored for a friendly target."""
    if target.owner == gs.player:
        return 1
    growth = target.production * eta if target.owner != -1 else 0
    return max(1, int(math.ceil(target.ships + growth + 1)))


def capture_need(gs, source, target):
    """Arrival-time ships needed to capture `target` from `source`.

    Garrison grows by production each tick for OWNED (enemy) planets; neutral
    (owner -1) planets do not produce in the engine, so their garrison is
    static. For a friendly target (reinforce) capture is not meaningful -> 1.
    Always >= 1.
    """
    if target.owner == gs.player:
        return 1
    send_guess = max(1, int(source.ships))
    eta = intercept_travel_turns(
        send_guess, source.x, source.y, target.id,
        gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
    )
    return capture_need_from_eta(gs, source, target, eta)


def resolve_amount(gs, source, target, bucket, available):
    """Map an amount bucket to an integer ship count, clamped to [0, available].
    Returns 0 when the bucket is not satisfiable (caller masks it out)."""
    if available <= 0:
        return 0
    name = config.AMOUNT_BUCKETS[bucket]
    if name == "capture_need":
        send = capture_need(gs, source, target)
    elif name == "capture_need_buffer":
        send = int(math.ceil(capture_need(gs, source, target) * config.AMOUNT_BUFFER_MULT))
    elif name == "frac_25":
        send = int(available * 0.25)
    elif name == "frac_50":
        send = int(available * 0.50)
    elif name == "frac_75":
        send = int(available * 0.75)
    elif name == "all_but_reserve":
        send = available - config.SOURCE_RESERVE
    else:  # pragma: no cover - contract guard
        raise ValueError(f"unknown amount bucket {name!r}")
    return max(0, min(int(send), int(available)))


class TurnMasker:
    """Per-turn legality state. Cheap masks + a lazy, cached `confirm`.

    Create one per turn. After a launch is confirmed call nothing extra --
    `confirm` already records the commitment. Use `commit` (mask-only, no
    aim_angle) when you have an externally-validated triple (action replay).
    """

    def __init__(self, gs, obs):
        self.gs = gs
        self.obs = obs
        self.committed = {}                       # planet_id -> ships committed
        self._aim_cache = {}                      # (src_id, tgt_id, send) -> angle|None
        self._pos_cache = PosCache()              # turn-scoped predicted-position memo (E3)
        self.launches = []                        # ordered (src_id, tgt_id, send, angle, eta)

        self.planet_ids = obs.planet_ids
        self._mine_rows = [
            r for r, pid in enumerate(self.planet_ids)
            if pid >= 0 and gs.planet_by_id.get(pid) is not None
            and gs.planet_by_id[pid].owner == gs.player
        ]
        self._valid_rows = [r for r, pid in enumerate(self.planet_ids) if pid >= 0]

    # -- helpers -------------------------------------------------------------
    def available(self, source):
        return int(source.ships) - self.committed.get(source.id, 0)

    def _src(self, row):
        return self.gs.planet_by_id.get(self.planet_ids[row])

    def _aim(self, source, target, send):
        """Cached aim_angle for (source, target, send); angle or None."""
        key = (source.id, target.id, send)
        if key not in self._aim_cache:
            self._aim_cache[key] = aim_angle(
                source.x, source.y, source.radius, target.id,
                self.gs.planet_by_id, self.gs.orbiting_planet_ids,
                self.gs.angular_velocity, send,
                self.gs.comet_groups, self.gs.comet_planet_ids, self.gs.turn,
                pos_cache=self._pos_cache,
            )
        return self._aim_cache[key]

    # -- cheap masks (no aim_angle) -----------------------------------------
    def source_mask(self):
        """bool[P_MAX]: my planets with spare ships this turn."""
        mask = [False] * config.P_MAX
        for r in self._mine_rows:
            if self.available(self._src(r)) > 0:
                mask[r] = True
        return mask

    def target_mask(self, source_row):
        """bool[P_MAX]: any planet != source (cheap reachability). Genuine
        unreachability (aim_angle None) is handled by `confirm` rejection."""
        mask = [False] * config.P_MAX
        src = self._src(source_row)
        if src is None or self.available(src) <= 0:
            return mask
        for r in self._valid_rows:
            if r != source_row:
                mask[r] = True
        return mask

    def amount_mask(self, source_row, target_row):
        """bool[N_AMOUNT_BUCKETS]: buckets resolving to 1..available."""
        mask = [False] * N_AMOUNT_BUCKETS
        src = self._src(source_row)
        tgt = self.gs.planet_by_id.get(self.planet_ids[target_row])
        if src is None or tgt is None:
            return mask
        avail = self.available(src)
        for b in range(N_AMOUNT_BUCKETS):
            if resolve_amount(self.gs, src, tgt, b, avail) > 0:
                mask[b] = True
        return mask

    # -- lazy authoritative check + commit ----------------------------------
    def confirm(self, source_row, target_row, bucket):
        """Resolve the send and verify aim_angle (cached). On success, record
        the commitment + the launch (with its angle and arrival eta) and return
        the integer send; on failure return 0 (caller should resample -- the
        pair/send is genuinely unreachable)."""
        src = self._src(source_row)
        tgt = self.gs.planet_by_id.get(self.planet_ids[target_row])
        if src is None or tgt is None:
            return 0
        send = resolve_amount(self.gs, src, tgt, bucket, self.available(src))
        if send <= 0:
            return 0
        angle = self._aim(src, tgt, send)
        if angle is None:
            return 0
        self.committed[src.id] = self.committed.get(src.id, 0) + send
        eta = self.gs.turn + intercept_travel_turns(
            send, src.x, src.y, tgt.id,
            self.gs.planet_by_id, self.gs.orbiting_planet_ids, self.gs.angular_velocity,
        )
        self.launches.append((src.id, tgt.id, send, angle, eta))
        return send

    def commit(self, source_row, target_row, bucket):
        """Record an externally validated launch without running aim_angle.

        Replay inversion already knows the logged move hit this source/target.
        BC cache building can use this to advance per-turn commitments after it
        maps the logged move into an amount bucket, avoiding the expensive live
        policy `confirm()` path.
        """
        src = self._src(source_row)
        tgt = self.gs.planet_by_id.get(self.planet_ids[target_row])
        if src is None or tgt is None:
            return 0
        send = resolve_amount(self.gs, src, tgt, bucket, self.available(src))
        if send <= 0:
            return 0
        self.committed[src.id] = self.committed.get(src.id, 0) + send
        self.launches.append((src.id, tgt.id, send, None, None))
        return send

    def inbound_by_row(self):
        """Raw ships committed *at* each target this turn, keyed by planet row.

        Parallel to `committed` (which is per-source): aggregates this turn's
        confirmed launches by target planet and maps them onto `planet_ids` rows.
        Feeds the target head's in-turn inbound feature so a turn can reinforce
        one target instead of redrawing it i.i.d. Returns list[float] length P_MAX."""
        by_id = {}
        for launch in self.launches:
            tgt_id, send = launch[1], launch[2]
            by_id[tgt_id] = by_id.get(tgt_id, 0) + send
        out = [0.0] * config.P_MAX
        if by_id:
            for r, pid in enumerate(self.planet_ids):
                if r >= config.P_MAX:
                    break
                if pid >= 0 and pid in by_id:
                    out[r] = float(by_id[pid])
        return out

    def any_source(self):
        return any(self.source_mask())
