from ..buffering import buffered_send
from ..geometry import aim_angle
from ..posture import game_stage
from ..scoring import biased_score, target_roi
from ..sources import source_reserve
from ..constants import TARGET_CHECK_LIMIT, COOP_MIN_PRODUCTION
from .capture import capture_need, capture_option
from .strike_group import local_strike_group, use_local_strike_group
from .types import AssignmentContext, Intent


def source_first_assignments(gs, view, target_pool, retention_floor, retention_mult, priority,
                              enemy_awareness, pending, committed=None, targeted=None,
                              posture=None, trace=None, source_contexts=None):
    ctx = AssignmentContext.fresh(gs, view, target_pool, pending, committed, targeted)
    stage       = game_stage(gs)
    finish_mode = posture is not None and posture.mode in ("finish", "press")

    if trace is not None:
        trace.append(
            f"[{priority}] pool={len(target_pool)}"
            f" ({sum(1 for t in target_pool if t.owner == -1)} neutral,"
            f" {sum(1 for t in target_pool if t.owner != -1)} enemy)"
            f" retention_floor={retention_floor} retention_mult={retention_mult:.2f}"
            f" enemy_awareness={enemy_awareness}"
        )

    coop_needed = _solo_pass(gs, view, target_pool, retention_floor, retention_mult, priority,
                             enemy_awareness, ctx, stage, finish_mode, trace, source_contexts)
    _coop_pass(gs, view, coop_needed, retention_floor, retention_mult, priority, enemy_awareness,
               ctx, stage, finish_mode, posture, trace, source_contexts)
    return ctx.intents


def _solo_pass(gs, view, target_pool, retention_floor, retention_mult, priority, enemy_awareness,
               ctx, stage, finish_mode, trace, source_contexts):
    coop_needed = []
    seen_coop = set()

    sources = sorted(gs.my_planets,
                     key=lambda p: p.ships - ctx.committed.get(p.id, 0),
                     reverse=True)

    for src in sources:
        src_ctx = source_contexts.get(src.id) if source_contexts else None
        if src_ctx is not None and src_ctx.allowed_priorities and priority not in src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (role={src_ctx.role} allowed={','.join(src_ctx.allowed_priorities)})")
            continue
        if src_ctx is not None and not src_ctx.allowed_priorities:
            if trace is not None:
                trace.append(f"  [#{src.id}]: skip {priority} (CRITICAL, no outgoing)")
            continue
        reserve   = source_reserve(src, retention_floor, retention_mult, gs, view, src_ctx)
        available = src.ships - ctx.committed.get(src.id, 0) - reserve
        if available <= 0:
            continue

        fi = {} if finish_mode else ctx.friendly_inbound

        scored = sorted(
            [(t, score, bias_note)
             for t in target_pool
             if t.id not in ctx.targeted
             for score, bias_note in [biased_score(t, src, available, gs, view, stage, src_ctx)]],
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

        top = uncovered[:TARGET_CHECK_LIMIT]
        if stage in ("mid", "late"):
            top = sorted(
                top,
                key=lambda x: target_roi(x[0], src, available, gs, view, stage,
                                          ctx.planned_support),
                reverse=True,
            )

        fired = False
        for target, score, bias_note in top:
            option = capture_option(target, src, available, fi, ctx.enemy_inbound,
                                    ctx.planned_support, enemy_awareness, gs)
            if option is None:
                if target.id not in ctx.targeted and target.id not in seen_coop:
                    if ((target.owner != -1 or target.production >= COOP_MIN_PRODUCTION)
                            and use_local_strike_group(target, gs, stage) > 0):
                        coop_needed.append(target)
                        seen_coop.add(target.id)
                if trace is not None:
                    trace.append(
                        f"  [#{src.id}->{target.id}]: capture_option failed -> coop"
                        f" (avail={available:.0f}, score={score:.1f},"
                        f" target_ships={target.ships}, target_prod={target.production}"
                        f"{bias_note})"
                    )
                continue
            needed, travel_turns = option
            # Planner tracks two counters per source:
            #  - committed (+= needed): planning view, drives subsequent decisions.
            #  - exec_committed (+= send): execution view, caps the buffered send
            #    so it matches what the executor will actually have available.
            cap = src.ships - ctx.exec_committed.get(src.id, 0)
            send = buffered_send(needed, src, target.id, gs, stage, cap)
            if aim_angle(src.x, src.y, src.radius, target.id,
                         gs.planet_by_id, gs.orbiting_planet_ids,
                         gs.angular_velocity, send) is None:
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
            if trace is not None:
                trace.append(
                    f"  [#{src.id}->{target.id}]: FIRE {send} (need={needed})"
                    f" (avail={available:.0f}, score={score:.1f},"
                    f" target_ships={target.ships}, target_prod={target.production}"
                    f"{bias_note})"
                )
            fired = True
            break
        if trace is not None and not fired and scored:
            tried = ",".join(f"#{t.id}({s:.1f}{b})" for t, s, b in scored[:TARGET_CHECK_LIMIT])
            trace.append(
                f"  [#{src.id}]: no fire"
                f" (avail={available:.0f}, reserve={reserve:.0f}, tried {tried})"
            )

    return coop_needed


def _coop_pass(gs, view, coop_needed, retention_floor, retention_mult, priority, enemy_awareness,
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
        selected, slowest_eta = local_strike_group(target, gs, view, ctx.committed, retention_floor, retention_mult,
                                                    fi, ctx.enemy_inbound, ctx.planned_support, enemy_awareness,
                                                    max_group_size=group_cap,
                                                    source_contexts=source_contexts)
        if selected is None:
            if trace is not None:
                trace.append(f"  [coop #{target.id}]: no viable strike group (cap={group_cap})")
            continue
        # No per-member buffering: send exactly the allocation from
        # local_strike_group. Per-member buffered_send inflates each wave
        # independently (2-2.5x), compounding across members and blowing
        # past reserves. TODO: revisit with group-level buffer if orbital
        # coop captures start failing — buffer the total needed once, then
        # distribute across members capped at available.
        coop_eta = gs.turn + slowest_eta
        for src_obj, ships in selected:
            ctx.intents.append(Intent(src_obj.id, target.id, ships, priority,
                                      group_id=target.id, eta=coop_eta))
            ctx.committed[src_obj.id] = ctx.committed.get(src_obj.id, 0) + ships
            ctx.exec_committed[src_obj.id] = ctx.exec_committed.get(src_obj.id, 0) + ships
        ctx.planned_support[target.id] = ctx.planned_support.get(target.id, 0) + sum(s for _, s in selected)
        ctx.targeted.add(target.id)
        if trace is not None:
            trace.append(
                f"  [coop #{target.id}]: FIRE group"
                f" {[(src_obj.id, ships) for src_obj, ships in selected]}"
                f" total={sum(ships for _, ships in selected)}"
            )
