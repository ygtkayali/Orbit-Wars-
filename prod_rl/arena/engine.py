"""V1: batched tensor port of the orbit_wars interpreter.

B games advance as one float64 tensor program. Semantics mirror the kaggle
interpreter step-for-step (see verify_engine.py for the parity gate):

  spawn comets -> launches (player order, move order) -> production ->
  planet paths (closed-form rotation from INITIAL positions; comet paths) ->
  fleet movement + swept collisions (first hit in planet LIST order) ->
  apply movement -> expire comets -> combat (per planet, per owner;
  exact ties annihilate) -> termination + winner-take-all rewards.

Exactness notes:
- Map generation, home assignment, and the full comet schedule are computed
  at reset by the ORIGINAL python module functions with the original RNG
  call order — bit-exact by construction, then frozen into tensors.
- Planet rotation is closed-form from initial state (no cumulative error).
- Integer-valued quantities (owners, ship counts) must match the reference
  exactly; positions are float64 with per-turn closed forms (planets) or
  short cumulative sums (fleets), verified to ~1e-9.
"""
from __future__ import annotations

import atexit
import math
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor

import torch

from ..loader import import_kaggle_make  # ensures kaggle_environments importable

import_kaggle_make()
from kaggle_environments.envs.orbit_wars import orbit_wars as OW  # noqa: E402

BOARD = OW.BOARD_SIZE
CENTER = OW.CENTER
SUN_RADIUS = OW.SUN_RADIUS
ROT_LIMIT = OW.ROTATION_RADIUS_LIMIT
SPAWN_STEPS = OW.COMET_SPAWN_STEPS
COMET_R = OW.COMET_RADIUS
COMET_PROD = OW.COMET_PRODUCTION
MAX_SPEED = 6.0          # configuration.shipSpeed default
COMET_SPEED = 4.0        # configuration.cometSpeed default
EPISODE_STEPS = 500
F_CAP = 256
M_CAP = 16               # max moves per player per turn


def _build_game(seed: int, players: int, max_steps: int = EPISODE_STEPS):
    """Replicate the interpreter init + comet schedule for one seed.

    `max_steps` bounds how far the game will actually be simulated. Comets spawn
    at fixed steps (COMET_SPAWN_STEPS, e.g. 50/150/250/350/450); a comet spawning
    after the rollout's horizon is never observed, so we skip its (expensive,
    pure-Python) `generate_comet_paths` call and stop the schedule walk at
    `max_steps`. The rotation table is likewise only computed out to `max_steps`.
    With the default `max_steps == EPISODE_STEPS` this is the full schedule —
    byte-identical to the unbounded build (the verify_engine parity path)."""
    S = min(EPISODE_STEPS, max_steps)
    rng = random.Random(seed)
    angvel = rng.uniform(0.025, 0.05)
    planets = OW.generate_planets(rng)           # [[id,-1,x,y,r,ships,prod],...]
    num_groups = len(planets) // 4
    home = rng.randint(0, num_groups - 1) if num_groups > 0 else 0
    base = home * 4
    if players == 2:
        planets[base][1] = 0; planets[base][5] = 10
        planets[base + 3][1] = 1; planets[base + 3][5] = 10
    else:
        for j in range(4):
            planets[base + j][1] = j; planets[base + j][5] = 10

    # Comet schedule: replay the interpreter's spawn bookkeeping. It depends
    # only on the seed, initial planets and prior comets — never on gameplay.
    initial = [p[:] for p in planets]
    comet_pids: list[int] = []
    events = []                                   # spawn entries
    live = {}                                     # pid -> (path, spawn_call)
    for s in range(S):
        # pre-launch expiry bookkeeping (mirrors interpreter list state)
        for pid in list(live):
            path, spawn_call = live[pid]
            idx = s - 1 - spawn_call              # path_index after last call
            if idx >= len(path):
                del live[pid]
                comet_pids.remove(pid)
                initial = [p for p in initial if p[0] != pid]
        if (s + 1) in SPAWN_STEPS:
            crng = random.Random(f"orbit_wars-comet-{seed}-{s + 1}")
            paths = OW.generate_comet_paths(initial, angvel, s + 1,
                                            comet_pids, COMET_SPEED, rng=crng)
            if paths:
                next_id = max(p[0] for p in initial) + 1
                ships = min(crng.randint(1, 99), crng.randint(1, 99),
                            crng.randint(1, 99), crng.randint(1, 99))
                for i, path in enumerate(paths):
                    pid = next_id + i
                    comet_pids.append(pid)
                    initial.append([pid, -1, -99.0, -99.0, COMET_R, ships, COMET_PROD])
                    live[pid] = (path, s)
                    events.append({"pid": pid, "spawn_call": s, "ships": ships,
                                   "path": path})
    # Rotation tables: positions are closed-form in step, so precompute every
    # planet's full trajectory with PYTHON math — bit-equal to the kaggle
    # engine's libm trig by construction (torch f64 trig differs by ~1e-9,
    # which can cross f32 rounding boundaries downstream in the planner view).
    rot_table = []
    for p in planets:
        pid_, _ow, x, y, r, _sh, _pr = p
        dx, dy = x - OW.CENTER, y - OW.CENTER
        rr = math.sqrt(dx * dx + dy * dy)
        if rr + r < OW.ROTATION_RADIUS_LIMIT:
            a0 = math.atan2(dy, dx)
            rot_table.append([
                (OW.CENTER + rr * math.cos(a0 + angvel * s),
                 OW.CENTER + rr * math.sin(a0 + angvel * s))
                for s in range(S + 1)])
        else:
            rot_table.append(None)
    return {"angvel": angvel, "planets": planets, "events": events,
            "rot_table": rot_table}


# -- optional parallel game construction --------------------------------------
# `_build_game` is pure-Python (no torch) and independent per seed, so the
# construction list-comprehension is embarrassingly parallel. It is also the
# dominant rollout-setup cost (~0.2-0.35 s/game: kaggle's generate_comet_paths +
# the rotation table). A persistent SPAWN-context process pool amortizes its
# one-time start/import cost across the many BatchedEngine builds of a training
# run. Spawn (not fork) is mandatory: the parent has torch threadpools live by
# the time it builds an engine mid-training, and fork inherits them into a
# deadlock. Results are deterministic per seed and returned in `seeds` order, so
# parallel construction is bit-identical to the serial path.
_BUILD_POOL: ProcessPoolExecutor | None = None
_BUILD_POOL_WORKERS = 0


def _shutdown_build_pool():
    global _BUILD_POOL
    if _BUILD_POOL is not None:
        _BUILD_POOL.shutdown(wait=False)
        _BUILD_POOL = None


def _get_build_pool(workers: int) -> ProcessPoolExecutor:
    global _BUILD_POOL, _BUILD_POOL_WORKERS
    if _BUILD_POOL is None or _BUILD_POOL_WORKERS != workers:
        _shutdown_build_pool()
        _BUILD_POOL = ProcessPoolExecutor(max_workers=workers,
                                          mp_context=mp.get_context("spawn"))
        _BUILD_POOL_WORKERS = workers
        atexit.register(_shutdown_build_pool)
    return _BUILD_POOL


def _physical_cores():
    """Physical core count from /proc/cpuinfo (unique physical-id/core-id pairs),
    or None if it can't be determined. _build_game is pure-Python and GIL-bound,
    so one worker saturates a *physical* core; running one per HYPER-THREAD just
    oversubscribes (measured: 8 workers on a 4-core box is ~2.5x slower than 4)."""
    try:
        pairs, cur = set(), {}
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    if "physical id" in cur and "core id" in cur:
                        pairs.add((cur["physical id"], cur["core id"]))
                    cur = {}
                    continue
                k, _, v = line.partition(":")
                k = k.strip()
                if k in ("physical id", "core id"):
                    cur[k] = v.strip()
        return len(pairs) or None
    except Exception:
        return None


def _default_build_workers() -> int:
    """Worker count for parallel construction when the caller passes none.

    Parallel build is ON by default, sized to what the environment allows AND can
    actually use in parallel: the min of the affinity set (cgroup/container-aware,
    e.g. Kaggle's CPU allotment) and the physical core count (avoids hyper-thread
    oversubscription). `ARENA_BUILD_WORKERS` overrides — 0 or 1 forces serial."""
    env = os.environ.get("ARENA_BUILD_WORKERS")
    if env is not None:
        return max(0, int(env))
    try:
        allowed = len(os.sched_getaffinity(0))        # respects cgroup/affinity limits
    except AttributeError:
        allowed = os.cpu_count() or 1                 # non-Linux fallback
    phys = _physical_cores()
    return max(1, min(allowed, phys) if phys else allowed)


def _build_games(seeds, players: int, S: int, workers: int):
    """Build one game dict per seed. With `workers > 1` and a large-enough batch,
    fan out across a persistent spawn pool; otherwise (and on ANY pool failure)
    fall back to the serial list comprehension. Output order == `seeds` order, so
    the result is identical to serial regardless of `workers`."""
    # Never fan out from inside a pool worker (a guard-less caller script would
    # otherwise make workers recursively spawn their own pools).
    if (workers and workers > 1 and mp.parent_process() is None
            and len(seeds) >= max(8, 2 * workers)):
        try:
            pool = _get_build_pool(workers)
            n = len(seeds)
            return list(pool.map(_build_game, seeds, [players] * n, [S] * n,
                                 chunksize=max(1, n // (workers * 4))))
        except Exception:
            _shutdown_build_pool()      # drop a broken pool; never block the run
    return [_build_game(s, players, S) for s in seeds]


class BatchedEngine:
    """B simultaneous orbit_wars games as tensors (float64, any device)."""

    def __init__(self, seeds, players: int = 2, device: str = "cpu",
                 max_steps: int | None = None, workers: int | None = None):
        self.B = B = len(seeds)
        self.A = players
        self.device = torch.device(device)
        # Only build the comet schedule / rotation table out to the horizon the
        # rollout will actually simulate. None == full episode (current behavior).
        self.S = EPISODE_STEPS if max_steps is None else min(EPISODE_STEPS, int(max_steps))
        # Construction fans out across a persistent spawn pool (see _build_games).
        # workers=None auto-sizes to the CPUs the environment allows (override via
        # ARENA_BUILD_WORKERS; small batches stay serial via the _build_games guard).
        if workers is None:
            workers = _default_build_workers()
        games = _build_games(seeds, players, self.S, workers)

        n_init = [len(g["planets"]) for g in games]
        n_com = [len(g["events"]) for g in games]
        self.P = P = max(ni + nc for ni, nc in zip(n_init, n_com))
        # Build all state on CPU (cheap scalar fills), then move to the target
        # device once at the end — per-element writes to a CUDA tensor are
        # pathologically slow.
        d = torch.device("cpu")
        f64 = torch.float64
        self.pid = torch.full((B, P), -1, dtype=torch.long, device=d)
        self.owner = torch.full((B, P), -1, dtype=torch.long, device=d)
        self.pos = torch.zeros(B, P, 2, dtype=f64, device=d)
        self.radius = torch.zeros(B, P, dtype=f64, device=d)
        self.ships = torch.zeros(B, P, dtype=f64, device=d)
        self.prod = torch.zeros(B, P, dtype=f64, device=d)
        self.alive = torch.zeros(B, P, dtype=torch.bool, device=d)
        self.is_comet = torch.zeros(B, P, dtype=torch.bool, device=d)
        # rotation params (non-comet planets): closed-form from initial state
        self.rotating = torch.zeros(B, P, dtype=torch.bool, device=d)
        self.orb_r = torch.zeros(B, P, dtype=f64, device=d)
        self.angle0 = torch.zeros(B, P, dtype=f64, device=d)
        self.init_pos = torch.zeros(B, P, 2, dtype=f64, device=d)
        # python-libm rotation table [B, P, S+1, 2] (bit-equal to kaggle engine)
        self.rot_pos = torch.zeros(B, P, self.S + 1, 2, dtype=f64, device=d)
        # comet schedule per slot
        self.spawn_call = torch.full((B, P), -10**9, dtype=torch.long, device=d)
        self.path_len = torch.zeros(B, P, dtype=torch.long, device=d)
        Lmax = max([len(e["path"]) for g in games for e in g["events"]] + [1])
        self.paths = torch.full((B, P, Lmax, 2), -99.0, dtype=f64, device=d)
        self.spawn_ships = torch.zeros(B, P, dtype=f64, device=d)
        self.angvel = torch.tensor([g["angvel"] for g in games], dtype=f64, device=d)

        for b, g in enumerate(games):
            for i, p in enumerate(g["planets"]):
                pid_, ow_, x, y, r, sh, pr = p
                self.pid[b, i] = pid_; self.owner[b, i] = ow_
                self.pos[b, i, 0] = x; self.pos[b, i, 1] = y
                self.radius[b, i] = r; self.ships[b, i] = sh; self.prod[b, i] = pr
                self.alive[b, i] = True
                self.init_pos[b, i, 0] = x; self.init_pos[b, i, 1] = y
                dx, dy = x - CENTER, y - CENTER
                rr = math.sqrt(dx * dx + dy * dy)
                if rr + r < ROT_LIMIT:
                    self.rotating[b, i] = True
                    self.orb_r[b, i] = rr
                    self.angle0[b, i] = math.atan2(dy, dx)
                    self.rot_pos[b, i] = torch.tensor(g["rot_table"][i], dtype=f64)
            for j, e in enumerate(g["events"]):
                i = len(g["planets"]) + j
                self.pid[b, i] = e["pid"]; self.owner[b, i] = -1
                self.radius[b, i] = COMET_R; self.prod[b, i] = COMET_PROD
                self.is_comet[b, i] = True
                self.spawn_call[b, i] = e["spawn_call"]
                self.spawn_ships[b, i] = e["ships"]
                L = len(e["path"])
                self.path_len[b, i] = L
                self.paths[b, i, :L] = torch.tensor(e["path"], dtype=f64)

        # fleets
        self.f_alive = torch.zeros(B, F_CAP, dtype=torch.bool, device=d)
        self.f_owner = torch.full((B, F_CAP), -1, dtype=torch.long, device=d)
        self.f_pos = torch.zeros(B, F_CAP, 2, dtype=f64, device=d)
        self.f_dir = torch.zeros(B, F_CAP, 2, dtype=f64, device=d)   # (cos, sin)
        self.f_ships = torch.zeros(B, F_CAP, dtype=f64, device=d)
        self.f_id = torch.full((B, F_CAP), -1, dtype=torch.long, device=d)
        self.f_from = torch.full((B, F_CAP), -1, dtype=torch.long, device=d)
        self.next_fleet_id = torch.zeros(B, dtype=torch.long, device=d)
        self.f_cursor = torch.zeros(B, dtype=torch.long, device=d)   # ring slot

        self.step_count = torch.zeros(B, dtype=torch.long, device=d)
        self.done = torch.zeros(B, dtype=torch.bool, device=d)
        self.rewards = torch.zeros(B, players, dtype=f64, device=d)

        # one-shot move of all state tensors to the target device
        if self.device != d:
            for k, v in list(self.__dict__.items()):
                if torch.is_tensor(v):
                    setattr(self, k, v.to(self.device))

    # -- helpers ---------------------------------------------------------------
    def _free_fleet_slot(self, b_mask):
        """First dead fleet slot per game (creation order is preserved among
        alive fleets because slots are only reused after death)."""
        dead = ~self.f_alive
        idx = torch.argmax(dead.to(torch.int64), dim=1)
        return idx

    def _apply_launches(self, moves):
        """Python-list launch path: pack moves into padded [B,A,L] tensors and
        route through the SINGLE tensor launch resolver, so the list path (used
        by verify_engine / debug) and the tensor path (used by rollouts) are the
        exact same code — no math.cos-vs-torch.cos divergence."""
        B, A = self.B, self.A
        L = max((len(moves[b][p] or []) for b in range(B) for p in range(A)),
                default=0)
        if L == 0:
            return
        f64 = torch.float64
        src = torch.zeros(B, A, L, dtype=torch.long)
        ang = torch.zeros(B, A, L, dtype=f64)
        shp = torch.zeros(B, A, L, dtype=f64)
        val = torch.zeros(B, A, L, dtype=torch.bool)
        for b in range(B):
            for p in range(A):
                for l, mv in enumerate(moves[b][p] or []):
                    if len(mv) != 3:
                        continue
                    src[b, p, l] = int(mv[0]); ang[b, p, l] = float(mv[1])
                    shp[b, p, l] = int(mv[2]); val[b, p, l] = True
        dev = self.device
        self._apply_launch_tensors({"src_pid": src.to(dev), "angle": ang.to(dev),
                                    "ships": shp.to(dev), "valid": val.to(dev)})

    def _apply_launch_tensors(self, launches):
        """Sequential launch resolution from padded tensors [B,A,L].

        Player and move-column order match the interpreter/list path, but each
        launch column is resolved for all games with tensor indexing. This keeps
        CUDA rollouts from materializing Python move lists every turn.
        """
        src_pid = launches["src_pid"]
        angle = launches["angle"]
        ships = launches["ships"]
        valid = launches["valid"]
        B, A, L = valid.shape
        d = self.device
        f64 = torch.float64
        bi = torch.arange(B, device=d)
        for p in range(A):
            for l in range(L):
                src = src_pid[:, p, l]
                n = torch.floor(ships[:, p, l].to(f64))
                src_match = (self.pid == src.view(B, 1)) & self.alive
                has_src = src_match.any(dim=1)
                src_slot = torch.argmax(src_match.to(torch.int64), dim=1)
                active = (valid[:, p, l] & ~self.done & has_src & (n > 0.0)
                          & (self.owner[bi, src_slot] == p)
                          & (self.ships[bi, src_slot] >= n))

                debit = torch.where(active, n, torch.zeros_like(n))
                self.ships[bi, src_slot] = self.ships[bi, src_slot] - debit

                free = torch.argmax((~self.f_alive).to(torch.int64), dim=1)
                old_alive = self.f_alive[bi, free]
                self.f_alive[bi, free] = old_alive | active
                self.f_owner[bi, free] = torch.where(
                    active, torch.full_like(free, p), self.f_owner[bi, free])

                ca = torch.cos(angle[:, p, l].to(f64))
                sa = torch.sin(angle[:, p, l].to(f64))
                r = self.radius[bi, src_slot]
                x = self.pos[bi, src_slot, 0] + ca * (r + 0.1)
                y = self.pos[bi, src_slot, 1] + sa * (r + 0.1)
                self.f_pos[bi, free, 0] = torch.where(active, x, self.f_pos[bi, free, 0])
                self.f_pos[bi, free, 1] = torch.where(active, y, self.f_pos[bi, free, 1])
                self.f_dir[bi, free, 0] = torch.where(active, ca, self.f_dir[bi, free, 0])
                self.f_dir[bi, free, 1] = torch.where(active, sa, self.f_dir[bi, free, 1])
                self.f_ships[bi, free] = torch.where(active, n, self.f_ships[bi, free])
                self.f_id[bi, free] = torch.where(active, self.next_fleet_id, self.f_id[bi, free])
                self.f_from[bi, free] = torch.where(active, src, self.f_from[bi, free])
                self.next_fleet_id = self.next_fleet_id + active.to(torch.long)

    def step(self, moves):
        """moves: per game, per player, list of [from_pid, angle, ships]."""
        B, P, A = self.B, self.P, self.A
        d = self.device
        act = ~self.done
        s = self.step_count.clone()                                   # current step

        # B. comet spawns: slots activate (off-board) when step+1 hits spawn
        spawn_now = (self.spawn_call == s.view(B, 1)) & self.is_comet & ~self.done.view(B, 1)
        self.alive |= spawn_now
        self.ships = torch.where(spawn_now, self.spawn_ships, self.ships)
        self.owner = torch.where(spawn_now, torch.full_like(self.owner, -1), self.owner)
        self.pos = torch.where(spawn_now.unsqueeze(-1),
                               torch.full_like(self.pos, -99.0), self.pos)

        # C. launches: exact player order, move order; sequential budgets.
        # Rollouts pass padded tensors and stay on-device; verifier/debug callers
        # can still pass Python move lists through the compatibility path.
        if isinstance(moves, dict):
            self._apply_launch_tensors(moves)
        else:
            self._apply_launches(moves)

        # D. production
        grow = self.alive & (self.owner >= 0) & act.view(B, 1)
        self.ships = torch.where(grow, self.ships + self.prod, self.ships)

        # E. planet paths (python-libm table lookup: bit-equal to kaggle engine)
        old_pos = self.pos.clone()
        s_idx = s.clamp(max=self.S).view(B, 1, 1, 1).expand(B, P, 1, 2)
        rot_new = self.rot_pos.gather(2, s_idx).squeeze(2)
        new_pos = torch.where((self.rotating & self.alive).unsqueeze(-1), rot_new, old_pos)
        # comets: path index = step - spawn_call
        idx = (s.view(B, 1) - self.spawn_call).clamp(min=0)
        on_path = self.is_comet & self.alive & (idx < self.path_len)
        gather_idx = idx.clamp(max=self.paths.shape[2] - 1)
        path_pos = self.paths.gather(
            2, gather_idx.view(B, P, 1, 1).expand(B, P, 1, 2)).squeeze(2)
        new_pos = torch.where(on_path.unsqueeze(-1), path_pos, new_pos)
        expiring = self.is_comet & self.alive & (idx >= self.path_len)   # stays put
        # first placement (idx==0 from off-board): no collision this tick
        check_coll = self.alive & ~(self.is_comet & (old_pos[..., 0] < 0))

        # F. fleet movement + swept collisions. CPU keeps using the live prefix;
        # CUDA uses the full fixed cap to avoid a per-turn host sync.
        if d.type == "cuda":
            Fh = F_CAP
        else:
            any_alive = self.f_alive.any(dim=0)
            Fh = int(any_alive.nonzero().max()) + 1 if bool(any_alive.any()) else 1
        fa = self.f_alive[:, :Fh] & act.view(B, 1)
        ln = torch.log(self.f_ships[:, :Fh].clamp(min=1.0)) / math.log(1000.0)
        speed = torch.minimum(1.0 + (MAX_SPEED - 1.0) * ln.clamp(min=0.0) ** 1.5,
                              torch.tensor(MAX_SPEED, dtype=torch.float64, device=d))
        f_old = self.f_pos[:, :Fh].clone()
        f_new = f_old + self.f_dir[:, :Fh] * speed.unsqueeze(-1)
        # swept pair test fleet[B,Fh] x planet[B,P]
        d0 = f_old.unsqueeze(2) - old_pos.unsqueeze(1)                  # [B,Fh,P,2]
        dv = (f_new - f_old).unsqueeze(2) - (new_pos - old_pos).unsqueeze(1)
        a = (dv * dv).sum(-1)
        bq = 2.0 * (d0 * dv).sum(-1)
        c = (d0 * d0).sum(-1) - (self.radius ** 2).unsqueeze(1)
        disc = bq * bq - 4.0 * a * c
        small_a = a < 1e-12
        hit_static = small_a & (c <= 0.0)
        sq = torch.sqrt(disc.clamp(min=0.0))
        t1 = (-bq - sq) / (2.0 * a).clamp(min=1e-300)
        t2 = (-bq + sq) / (2.0 * a).clamp(min=1e-300)
        hit_moving = (~small_a) & (disc >= 0.0) & (t2 >= 0.0) & (t1 <= 1.0)
        hits = (hit_static | hit_moving) & check_coll.unsqueeze(1) & fa.unsqueeze(2)
        # First hit in slot (list) order = the interpreter's planet-loop break.
        # torch.argmax tie-breaking is CPU-only first-index; on CUDA it is
        # undefined, so a multi-planet swept hit would land on the WRONG planet.
        # Device-stable first-True index via amin over slot indices.
        pidx = torch.arange(P, device=d).view(1, 1, P)
        first = torch.where(hits, pidx, torch.full_like(pidx, P)).amin(dim=2)  # [B,Fh]
        landed = first < P
        first = torch.where(landed, first, torch.zeros_like(first))

        oob = fa & ~landed & ~((f_new[..., 0] >= 0) & (f_new[..., 0] <= BOARD)
                               & (f_new[..., 1] >= 0) & (f_new[..., 1] <= BOARD))
        # sun segment distance
        v = f_old; w = f_new
        seg = w - v
        l2 = (seg * seg).sum(-1)
        cpt = torch.tensor([CENTER, CENTER], dtype=torch.float64, device=d)
        t = ((cpt - v) * seg).sum(-1) / l2.clamp(min=1e-300)
        t = t.clamp(0.0, 1.0)
        t = torch.where(l2 < 1e-300, torch.zeros_like(t), t)
        proj = v + t.unsqueeze(-1) * seg
        sun_hit = fa & ~landed & ~oob & ((proj - cpt).norm(dim=-1) < SUN_RADIUS)

        self.f_pos[:, :Fh] = f_new
        self.pos = torch.where(self.alive.unsqueeze(-1), new_pos, self.pos)

        # H. combat: scatter landed fleets per (planet, owner)
        buckets = torch.zeros(B, P, A, dtype=torch.float64, device=d)
        if d.type == "cuda":
            bi = torch.arange(B, device=d).view(B, 1).expand(B, Fh).reshape(-1)
            fi = torch.arange(Fh, device=d).view(1, Fh).expand(B, Fh).reshape(-1)
            landed_f = landed.reshape(-1)
            pi = torch.where(landed_f, first.reshape(-1), torch.zeros_like(bi))
            oi_raw = self.f_owner[:, :Fh].reshape(-1)
            oi = torch.where(landed_f & (oi_raw >= 0), oi_raw, torch.zeros_like(oi_raw))
            vals = torch.where(landed_f, self.f_ships[:, :Fh].reshape(-1),
                               torch.zeros_like(landed_f, dtype=torch.float64))
            buckets.index_put_((bi, pi, oi), vals, accumulate=True)
        elif bool(landed.any()):
            bi, fi = torch.nonzero(landed, as_tuple=True)
            pi = first[bi, fi]
            oi = self.f_owner[:, :Fh][bi, fi]
            buckets.index_put_((bi, pi, oi), self.f_ships[:, :Fh][bi, fi],
                               accumulate=True)
        # combat planets: alive and NOT expiring this tick
        fight = self.alive & ~expiring & (buckets.sum(-1) > 0)
        top2 = torch.topk(buckets, k=min(2, A), dim=-1)
        top_ships = top2.values[..., 0]
        second = top2.values[..., 1] if A > 1 else torch.zeros_like(top_ships)
        top_owner = top2.indices[..., 0]
        survivor = top_ships - second
        tie = top_ships == second
        surv_ships = torch.where(tie, torch.zeros_like(survivor), survivor)
        has_surv = fight & (surv_ships > 0)
        same_owner = has_surv & (self.owner == top_owner)
        self.ships = torch.where(same_owner, self.ships + surv_ships, self.ships)
        attack = has_surv & (self.owner != top_owner)
        new_ships = self.ships - surv_ships
        flipped = attack & (new_ships < 0)
        self.ships = torch.where(attack, torch.where(flipped, -new_ships, new_ships),
                                 self.ships)
        self.owner = torch.where(flipped, top_owner, self.owner)

        # finalize fleet removals
        self.f_alive[:, :Fh] = fa & ~landed & ~oob & ~sun_hit
        # expired comets leave the board now
        self.alive = self.alive & ~expiring

        # I. termination — the interpreter compares the ENTRY step value
        time_up = s >= EPISODE_STEPS - 2
        self.step_count = torch.where(act, self.step_count + 1, self.step_count)
        owner_alive = torch.zeros(B, A, dtype=torch.bool, device=d)
        for p in range(A):
            owner_alive[:, p] = ((self.alive & (self.owner == p)).any(dim=1)
                                 | (self.f_alive & (self.f_owner == p)).any(dim=1))
        n_alive = owner_alive.sum(dim=1)
        newly_done = act & ((n_alive <= 1) | time_up)
        score = torch.zeros(B, A, dtype=torch.float64, device=d)
        for p in range(A):
            score[:, p] = ((self.ships * (self.alive & (self.owner == p))).sum(dim=1)
                           + (self.f_ships * (self.f_alive & (self.f_owner == p))).sum(dim=1))
        mx = score.max(dim=1, keepdim=True).values
        rew = torch.where((score == mx) & (mx > 0), 1.0, -1.0)
        self.rewards = torch.where(newly_done.view(B, 1), rew, self.rewards)
        self.done |= newly_done
