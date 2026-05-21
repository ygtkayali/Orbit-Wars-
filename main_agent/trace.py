import sys

from .analysis import inbound_friendly_ships, threat_info


DEBUG_TRACE = False


def _trace_sources(source_contexts, trace):
    for ctx in sorted(source_contexts.values(), key=lambda c: c.planet_id):
        trace.append(
            f"  [source] #{ctx.planet_id}: role={ctx.role}"
            f" allowed={','.join(ctx.allowed_priorities) or '-'}"
            f" reserve_mult={ctx.reserve_mult:.1f}"
            f" security={ctx.security:.2f}"
            f" orbiting={ctx.is_orbiting} exposed={ctx.is_exposed}"
            f" threatened={ctx.is_threatened} critical={ctx.is_critical}"
            f" ({ctx.reason})"
        )


def _trace_threats(gs, trace):
    any_threat = False
    for planet in gs.my_planets:
        tl, eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id,
                              gs.orbiting_planet_ids, gs.angular_velocity)
        if tl > 0:
            already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id,
                                             gs.orbiting_planet_ids, gs.angular_velocity)
            trace.append(
                f"  [threat] #{planet.id}(prod={planet.production}):"
                f" net={tl - already:.0f} eta={eta}"
            )
            any_threat = True
    if not any_threat:
        trace.append("  [threat] none")


def emit_turn_trace(turn, trace):
    if DEBUG_TRACE and trace:
        print(f"\n=== Turn {turn} ===", file=sys.stderr)
        print("\n".join(trace), file=sys.stderr)
