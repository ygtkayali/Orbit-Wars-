import sys


DEBUG_TRACE = True
_last_posture = None


def reset_trace_state():
    global _last_posture
    _last_posture = None


def trace_posture_transition(posture, trace):
    global _last_posture
    if trace is None:
        return
    if posture.mode != _last_posture:
        previous = _last_posture or "start"
        trace.append(
            f"[posture] {previous} -> {posture.mode}"
            f" reason=advantage value={posture.advantage:.2f}"
            f" prod_share={posture.prod_share:.2f}"
            f" ship_share={posture.ship_share:.2f}"
            f" available_ratio={posture.available_ratio:.2f}"
        )
        _last_posture = posture.mode


def trace_intent_context(intents, gs, posture, trace):
    if trace is None:
        return
    for intent in intents:
        target = gs.planet_by_id.get(intent.target_planet_id)
        if target is None:
            target_owner = "missing"
        elif target.owner == -1:
            target_owner = "neutral"
        elif target.owner == gs.player:
            target_owner = "friendly"
        else:
            target_owner = "enemy"
        trace.append(
            f"[intent] priority={intent.priority}"
            f" #{intent.from_planet_id}->{intent.target_planet_id}"
            f" ships={intent.num_ships}"
            f" target_owner={target_owner}"
            f" posture={posture.mode}"
        )


def _trace_sources(source_contexts, trace):
    for ctx in sorted(source_contexts.values(), key=lambda c: c.planet_id):
        trace.append(
            f"  [source] #{ctx.planet_id}: role={ctx.role}"
            f" allowed={','.join(ctx.allowed_priorities) or '-'}"

            f" security={ctx.security:.2f}"
            f" orbiting={ctx.is_orbiting} exposed={ctx.is_exposed}"
            f" threatened={ctx.is_threatened} critical={ctx.is_critical}"
            f" ({ctx.reason})"
        )


def _trace_threats(gs, view, trace):
    any_threat = False
    for planet in gs.my_planets:
        tl, eta = view.threat[planet.id]
        if tl > 0:
            already = view.inbound_friendly[planet.id]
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
