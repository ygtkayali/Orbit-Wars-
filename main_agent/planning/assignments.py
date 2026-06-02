from ..buffering import buffered_send
from ..geometry import aim_angle
from ..posture import game_stage
from ..scoring import biased_score, prospective_retention_need, target_roi
from ..sources import source_reserve
import math
from ..constants import TARGET_CHECK_LIMIT, COOP_MIN_PRODUCTION, COOP_BUFFER_MULT, ATTACK_ROI_FLOOR
from .capture import capture_need, capture_option
from .strike_group import local_strike_group, use_local_strike_group
from .types import AssignmentContext, Intent


def source_first_assignments(gs, view, target_pool, priority, enemy_awareness,
                              pending, committed=None, targeted=None,
                              posture=None, trace=None, source_contexts=None,
                              objective=None):
    ctx = AssignmentContext.fresh(gs, view, target_pool, pending, committed, targeted)
    stage       = game_stage(gs)
    finish_mode = posture is not None and posture.mode in ("finish", "press")
    objective_ids = (frozenset(objective["wedge_ids"])
                     if objective and objective.get("wedge_ids") else None)

    if trace is not None:
        trace.append(
            f"[{priority}] pool={len(target_pool)}"
            f" ({sum(1 for t in target_pool if t.owner == -1)} neutral,"
            f" {sum(1 for t in target_pool if t.owner != -1)} enemy)"
            f" enemy_awareness={enemy_awareness}"
        )

    coop_needed = _solo_pass(gs, view, target_pool, priority,
                             enemy_awareness, ctx, stage, finish_mode, trace, source_contexts,
                             objective_ids)
    _coop_pass(gs, view, coop_needed, priority, enemy_awareness,
               ctx, stage, finish_mode, posture, trace, source_contexts)
    return ctx.intents


def _solo_pass(gs, view, target_pool, priority, enemy_awareness,
               ctx, stage, finish_mode, trace, source_contexts, objective_ids=None):
    """Global highest-score-first solo allocation.

    Instead of iterating sources by ship count and letting each fire once at its
    own best target, we score every (source, target) pair, then repeatedly fire
    the single globally best-ranked feasible pair, recomputing after each fire.

    Ranking key per pair: target_roi in mid/late, biased_score in early. In both
    cases biased_score still gates the candidate set (top-K per source) exactly as
    before; only the across-source ordering of who fires first changes.

    One-fire-per-source cap is kept: a source drops out after it fires once.

    Optimization: a non-firing source's availability and scores are invariant
    across the pass (committed only changes for the source that fires, and that
    source then drops out; planned_support only grows for already-targeted
    targets). So each source's scored candidate list is computed once up front and
    reused; we only re-pick the best live pair each iteration.
    """
    coop_needed = []
    seen_coop = set()
    use_roi = stage in ("mid", "late")

    # Per-source candidate lists, built once. Each entry:
    #   {src, src_ctx, available, items: [(target, score, bias_note, key), ...]}
    candidates = []
    for src in gs.my_planets:
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        if src_ctx is not None and src_ctx.allowed_priorities and priority not in src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (role={src_ctx.role} allowed={','.join(src_ctx.allowed_priorities)})")
            continue
        if src_ctx is not None and not src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (CRITICAL, no outgoing)")
            continue
        reserve   = source_reserve(src, gs, view, src_ctx)
        available = src.ships - ctx.committed.get(src.id, 0) - reserve
        if available <= 0:
            continue

        scored = sorted(
            [(t, score, bias_note)
             for t in target_pool
             if t.id not in ctx.targeted
             for score, bias_note in [biased_score(t, src, available, gs, view, stage,
                                                    src_ctx, objective_ids)]],
            key=lambda x: x[1],
            reverse=True,
        )

        uncovered = []
        for t, s, b in scored:
            if capture_need(t, 0, ctx.friendly_inbound, ctx.enemy_inbound,
                            ctx.planned_support, enemy_awareness) <= 0:
                ctx.targeted.add(t.id)
                if trace is not None:
                    trace.append(f"  [#{src.id}->{t.id}]: skip, already covered by in-flight ships")
            else:
                uncovered.append((t, s, b))

        items = []
        for t, s, b in uncovered[:TARGET_CHECK_LIMIT]:
            key = target_roi(t, src, available, gs, view, stage,
                             ctx.planned_support, objective_ids) if use_roi else s
            items.append((t, s, b, key))
        if items:
            candidates.append({"src": src, "src_ctx": src_ctx,
                               "available": available, "items": items})

    fired_sources = set()      # cap: at most one solo fire per source
    dead_pairs = set()         # (src_id, target_id) pairs that failed capture/aim

    while True:
        best = None  # (key, cand, target, score, bias_note)
        for cand in candidates:
            if cand["src"].id in fired_sources:
                continue
            for t, s, b, key in cand["items"]:
                if t.id in ctx.targeted or (cand["src"].id, t.id) in dead_pairs:
                    continue
                if best is None or key > best[0]:
                    best = (key, cand, t, s, b)
        if best is None:
            break

        # Mid/late ROI floor: `best[0]` is the max ranking key among all remaining
        # live pairs (in mid/late this key is target_roi). If even the best is below
        # the floor, every remaining pair is too, so stop firing and let the
        # remaining sources hold their ships rather than dump them into low-value
        # leftover targets.
        if use_roi and best[0] < ATTACK_ROI_FLOOR:
            if trace is not None:
                trace.append(
                    f"  [hold]: best remaining roi={best[0]:.1f} < floor {ATTACK_ROI_FLOOR:.1f}"
                    f" (#{best[1]['src'].id}->{best[2].id}); sources hold"
                )
            break

        best_key, cand, target, score, bias_note = best
        src       = cand["src"]
        available = cand["available"]
        fi = {} if finish_mode else ctx.friendly_inbound
        retention = prospective_retention_need(target, gs, view, stage)

        option = capture_option(target, src, available, fi, ctx.enemy_inbound,
                                ctx.planned_support, enemy_awareness, gs)
        if option is None:
            dead_pairs.add((src.id, target.id))
            if target.id not in ctx.targeted and target.id not in seen_coop:
                if ((target.owner != -1 or target.production >= COOP_MIN_PRODUCTION)
                        and use_local_strike_group(target, gs, stage) > 0):
                    coop_needed.append(target)
                    seen_coop.add(target.id)
            if trace is not None:
                trace.append(
                    f"  [#{src.id}->{target.id}]: capture_option failed -> coop"
                    f" (avail={available:.0f}, score={score:.1f},"
                    f" retain={retention} score-only, reason=capture,"
                    f" target_ships={target.ships}, target_prod={target.production}"
                    f"{bias_note})"
                )
            continue

        needed, travel_turns, capture_needed = option
        old_retention_blocked = needed + retention > available
        # Planner tracks two counters per source:
        #  - committed (+= needed): planning view, drives subsequent decisions.
        #  - exec_committed (+= send): execution view, caps the buffered send
        #    so it matches what the executor will actually have available.
        cap = src.ships - ctx.exec_committed.get(src.id, 0)
        send = buffered_send(needed, src, target.id, gs, stage, cap)
        if aim_angle(src.x, src.y, src.radius, target.id,
                     gs.planet_by_id, gs.orbiting_planet_ids,
                     gs.angular_velocity, send, turn=gs.turn) is None:
            dead_pairs.add((src.id, target.id))
            if trace is not None:
                trace.append(
                    f"  [#{src.id}->{target.id}]: aim_angle failed"
                    f" (needed={needed}, send={send}, score={score:.1f}{bias_note})"
                )
            continue

        ctx.intents.append(Intent(src.id, target.id, send, priority,
                                  min_capture=int(needed),
                                  eta=gs.turn + travel_turns))
        ctx.committed[src.id] = ctx.committed.get(src.id, 0) + needed
        ctx.exec_committed[src.id] = ctx.exec_committed.get(src.id, 0) + send
        ctx.planned_support[target.id] = ctx.planned_support.get(target.id, 0) + needed
        ctx.targeted.add(target.id)
        fired_sources.add(src.id)
        if trace is not None:
            roi_note = f" roi={best_key:.1f}" if use_roi else ""
            trace.append(
                f"  [#{src.id}->{target.id}]: FIRE {send}"
                f" (capture={capture_needed}, retain={retention} score-only,"
                f" need={needed}, old_retain_blocked={old_retention_blocked})"
                f" (avail={available:.0f}, score={score:.1f},{roi_note}"
                f" target_ships={target.ships}, target_prod={target.production}"
                f"{bias_note})"
            )

    return coop_needed


def _coop_pass(gs, view, coop_needed, priority, enemy_awareness,
               ctx, stage, finish_mode, posture, trace, source_contexts):
    for target in coop_needed:
        if target.id in ctx.targeted:
            continue
        group_cap = use_local_strike_group(target, gs, stage, posture)
        if group_cap <= 0:
            if trace is not None:
                trace.append(f"  [coop #{target.id}]: skipped (group_cap=0 for stage={stage})")
            continue
        fi = {} if finish_mode else ctx.friendly_inbound
        retention = prospective_retention_need(target, gs, view, stage)
        selected, slowest_eta = local_strike_group(target, gs, view, ctx.committed,
                                                    fi, ctx.enemy_inbound, ctx.planned_support, enemy_awareness,
                                                    max_group_size=group_cap,
                                                    source_contexts=source_contexts, stage=stage)
        if selected is None:
            if trace is not None:
                trace.append(
                    f"  [coop #{target.id}]: no viable strike group"
                    f" (cap={group_cap}, retain={retention} score-only)"
                )
            continue
        # Buffer the group total once, distribute extra across members up to
        # remaining capacity. Avoids per-member compounding.
        extra = math.ceil(sum(s for _, s in selected) * (COOP_BUFFER_MULT - 1.0))
        buffered = []
        for src_obj, ships in selected:
            remaining = src_obj.ships - ctx.exec_committed.get(src_obj.id, 0) - ships
            add = min(extra, max(0, remaining))
            buffered.append((src_obj, ships + add))
            extra -= add
        coop_eta = gs.turn + slowest_eta
        for src_obj, ships in buffered:
            ctx.intents.append(Intent(src_obj.id, target.id, ships, priority,
                                      group_id=target.id, eta=coop_eta))
            ctx.committed[src_obj.id] = ctx.committed.get(src_obj.id, 0) + ships
            ctx.exec_committed[src_obj.id] = ctx.exec_committed.get(src_obj.id, 0) + ships
        ctx.planned_support[target.id] = ctx.planned_support.get(target.id, 0) + sum(s for _, s in buffered)
        ctx.targeted.add(target.id)
        if trace is not None:
            trace.append(
                f"  [coop #{target.id}]: FIRE group"
                f" {[(src_obj.id, ships) for src_obj, ships in selected]}"
                f" total={sum(ships for _, ships in selected)} retain={retention} score-only"
            )
