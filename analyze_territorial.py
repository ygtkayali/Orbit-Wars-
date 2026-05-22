"""Inspect what the territorial-security multiplier actually does to scoring.

Two parts:
  PART A: synthetic scenarios with hand-built planets so we can read the math.
  PART B: instrumentation hook so you can drop into a real game turn and dump.

Run:
    python analyze_territorial.py
"""
import math
from types import SimpleNamespace

# Avoid importing main_agent.tactical (which would pull SourceContext etc.).
# We only need a handful of pure functions.
from main_agent.constants import (
    SUN_X, SUN_Y, SECURITY_HALFLIFE,
    HOLD_HALFLIFE, HOLD_HALFLIFE_EARLY,
    PROD_VALUE_EXP, EARLY_PROD_VALUE_EXP,
    COUNTER_ATTACK_RADIUS, COUNTER_ATTACK_FACTOR,
)
from main_agent.geometry import distance, intercept_travel_turns
from main_agent.sources import _security_at


def _security(view, target_id, gs):
    return _security_at(gs.planet_by_id[target_id].x,
                        gs.planet_by_id[target_id].y, gs)


def _score_target_isolated(target, src, available, gs, stage, target_security,
                            inbound_enemy_at_target):
    """Reimplements score_target so we can sweep W without monkeypatching."""
    travel = intercept_travel_turns(available, src.x, src.y, target.id,
                                    gs.planet_by_id, gs.orbiting_planet_ids,
                                    gs.angular_velocity)
    useful = max(0, gs.turns_remaining - travel)
    if stage == "late" and useful <= 0:
        return -1e9, 0, 0
    halflife = HOLD_HALFLIFE_EARLY if stage == "early" else HOLD_HALFLIFE
    dist_discount = math.exp(-travel / halflife)
    owner_factor = 1.5 if target.owner != -1 else 1.0
    pressure = 1.0 / (1.0 + 0.05 * inbound_enemy_at_target)
    # Skip counter_attack_factor for simplicity (no fleets near targets in mock).
    garrison_cost = target.ships + 1 + (target.production * travel if target.owner != -1 else 0)
    if stage == "early":
        gross_base = (target.production ** EARLY_PROD_VALUE_EXP * useful
                      * dist_discount * owner_factor * pressure)
        score = gross_base / max(1, garrison_cost)
    else:
        gross_base = (target.production ** PROD_VALUE_EXP * useful
                      * dist_discount * owner_factor * pressure)
        score = gross_base - garrison_cost
    return score, gross_base, travel


def _adjusted(score_no_terr, gross_base, garrison_cost_part, security, weight, stage):
    """Apply the current experiment: territorial multiplier in early only."""
    if stage != "early" or weight == 0.0:
        return score_no_terr
    territorial = (1.0 - weight) + weight * security
    new_gross = gross_base * territorial
    return new_gross / max(1, garrison_cost_part)


def synthetic_table():
    # Opening-ish: my cluster bottom-left, enemy cluster top-right, contested middle.
    planets = []
    def p(pid, owner, ships, prod, x, y, radius=5.0):
        pl = SimpleNamespace(id=pid, owner=owner, ships=ships, production=prod,
                             x=x, y=y, radius=radius)
        planets.append(pl)
        return pl

    src = p(0, 0, 80, 3, x=40.0, y=40.0)
    p(1, 0, 60, 2, x=45.0, y=55.0)   # second friendly nearby
    p(2, 0, 50, 2, x=30.0, y=45.0)

    # Targets:
    nt_close   = p(20, -1, 8,  3, x=60.0, y=55.0)   # close neutral, mid-prod
    nt_mid     = p(21, -1, 12, 2, x=100.0, y=100.0) # middle of board, low prod
    nt_deep    = p(22, -1, 6,  4, x=140.0, y=130.0) # deep in enemy area, high prod
    en_near    = p(30, 1, 30,  2, x=85.0, y=75.0)   # nearer enemy
    en_fat     = p(31, 1, 100, 4, x=150.0, y=150.0) # fat far enemy ("meaningless target?")
    en_weak    = p(32, 1, 10,  1, x=160.0, y=120.0) # weak deep enemy

    # Enemy planets for security map
    p(40, 1, 40, 3, x=155.0, y=145.0)
    p(41, 1, 30, 2, x=145.0, y=130.0)

    gs = SimpleNamespace(
        player=0,
        turn=40,
        turns_remaining=460,
        angular_velocity=0.0,
        comet_planet_ids=set(),
        planets=planets,
        my_planets=[p for p in planets if p.owner == 0],
        enemy_planets=[p for p in planets if p.owner == 1],
        neutral_planets=[p for p in planets if p.owner == -1],
        my_fleets=[],
        enemy_fleets=[],
        planet_by_id={p.id: p for p in planets},
        orbiting_planet_ids=set(),
    )

    targets = [nt_close, nt_mid, nt_deep, en_near, en_fat, en_weak]
    stage = "early"
    available = 60  # ships src can send

    # Pre-compute security per target
    sec = {t.id: _security_at(t.x, t.y, gs) for t in targets}

    print("=" * 90)
    print(f"SYNTHETIC SCENARIO — source #{src.id} at ({src.x:.0f},{src.y:.0f})"
          f" with {src.ships} ships, stage={stage}")
    print(f"  My cluster: bottom-left  |  Enemy cluster: top-right")
    print("=" * 90)

    # Get raw scores (no territorial)
    rows = []
    for t in targets:
        score, gross, travel = _score_target_isolated(t, src, available, gs, stage,
                                                      sec[t.id], 0)
        garrison_cost = t.ships + 1 + (t.production * travel if t.owner != -1 else 0)
        # Raw score has no territorial multiplier; table columns apply weights.
        rows.append({
            "id": t.id,
            "kind": ("neutral" if t.owner == -1 else "enemy"),
            "ships": t.ships,
            "prod": t.production,
            "dist": distance(src.x, src.y, t.x, t.y),
            "travel": travel,
            "security": sec[t.id],
            "raw_gross": gross,
            "garrison_cost": garrison_cost,
            "raw_score": score,
        })

    header = (f"{'tgt':>4} {'kind':>8} {'ships':>5} {'prod':>4} {'dist':>5} "
              f"{'trv':>3} {'secur':>6} {'raw':>8} "
              f"{'W=.1':>8} {'W=.3':>8} {'W=.5':>8} {'W=.8':>8}")
    print(header)
    print("-" * len(header))

    weights = [0.0, 0.1, 0.3, 0.5, 0.8]
    for r in rows:
        adjusted = {}
        for w in weights:
            terr = (1.0 - w) + w * r["security"]
            adjusted[w] = r["raw_gross"] * terr / max(1, r["garrison_cost"])
        print(f"#{r['id']:>3} {r['kind']:>8} {r['ships']:>5} {r['prod']:>4} "
              f"{r['dist']:>5.1f} {r['travel']:>3} {r['security']:>6.2f} "
              f"{r['raw_score']:>8.1f} "
              f"{adjusted[0.1]:>8.1f} {adjusted[0.3]:>8.1f} "
              f"{adjusted[0.5]:>8.1f} {adjusted[0.8]:>8.1f}")

    # Show the ordering at each W
    print()
    print("ORDERING (highest score first) per W:")
    for w in weights:
        ranked = sorted(rows, key=lambda r: (
            r["raw_gross"] * ((1.0 - w) + w * r["security"])) / max(1, r["garrison_cost"]),
                        reverse=True)
        order = " > ".join(f"#{r['id']}({r['kind'][0]})" for r in ranked)
        print(f"  W={w:.1f}: {order}")

    print()
    print("OBSERVATIONS:")
    print(f"  - security range across targets: "
          f"{min(r['security'] for r in rows):.2f} to "
          f"{max(r['security'] for r in rows):.2f}")
    print(f"  - early-only multiplier range at W=0.3: "
          f"{(1-0.3) + 0.3*min(r['security'] for r in rows):.3f} to "
          f"{(1-0.3) + 0.3*max(r['security'] for r in rows):.3f}")


def synthetic_table_late():
    """Late game: my side has consolidated, enemy is shrinking, contested middle."""
    planets = []
    def p(pid, owner, ships, prod, x, y, radius=5.0):
        pl = SimpleNamespace(id=pid, owner=owner, ships=ships, production=prod,
                             x=x, y=y, radius=radius)
        planets.append(pl)
        return pl

    src = p(0, 0, 200, 4, x=50.0, y=50.0)
    p(1, 0, 150, 3, x=60.0, y=70.0)
    p(2, 0, 100, 3, x=40.0, y=60.0)
    p(3, 0, 80,  2, x=70.0, y=50.0)
    p(4, 0, 120, 3, x=55.0, y=90.0)

    # Enemy holdouts
    en1 = p(20, 1, 50,  3, x=140.0, y=120.0)
    en2 = p(21, 1, 200, 4, x=160.0, y=150.0) # fat hardened
    en3 = p(22, 1, 30,  2, x=130.0, y=80.0)  # closer weaker
    en4 = p(23, 1, 80,  3, x=170.0, y=160.0) # deep fat

    nt = p(30, -1, 15, 2, x=100.0, y=100.0)

    gs = SimpleNamespace(
        player=0,
        turn=400, turns_remaining=100,
        angular_velocity=0.0,
        comet_planet_ids=set(),
        planets=planets,
        my_planets=[p for p in planets if p.owner == 0],
        enemy_planets=[p for p in planets if p.owner == 1],
        neutral_planets=[p for p in planets if p.owner == -1],
        my_fleets=[],
        enemy_fleets=[],
        planet_by_id={p.id: p for p in planets},
        orbiting_planet_ids=set(),
    )

    targets = [en1, en2, en3, en4, nt]
    stage = "late"
    available = 180

    sec = {t.id: _security_at(t.x, t.y, gs) for t in targets}

    print()
    print("=" * 90)
    print(f"LATE-GAME SCENARIO — source #{src.id} at ({src.x:.0f},{src.y:.0f})"
          f" with {src.ships} ships, stage={stage}")
    print("=" * 90)

    rows = []
    for t in targets:
        score, gross, travel = _score_target_isolated(t, src, available, gs, stage,
                                                      sec[t.id], 0)
        garrison_cost = t.ships + 1 + (t.production * travel if t.owner != -1 else 0)
        rows.append({
            "id": t.id, "kind": ("neutral" if t.owner == -1 else "enemy"),
            "ships": t.ships, "prod": t.production,
            "dist": distance(src.x, src.y, t.x, t.y),
            "travel": travel, "security": sec[t.id],
            "raw_gross": gross, "garrison_cost": garrison_cost,
            "raw_score": score,
        })

    header = (f"{'tgt':>4} {'kind':>8} {'ships':>5} {'prod':>4} {'dist':>5} "
              f"{'trv':>3} {'secur':>6} {'raw':>8} "
              f"{'W=.1':>8} {'W=.3':>8} {'W=.5':>8} {'W=.8':>8}")
    print(header)
    print("-" * len(header))

    weights = [0.0, 0.1, 0.3, 0.5, 0.8]
    for r in rows:
        adjusted = {}
        for w in weights:
            adjusted[w] = r["raw_score"]
        print(f"#{r['id']:>3} {r['kind']:>8} {r['ships']:>5} {r['prod']:>4} "
              f"{r['dist']:>5.1f} {r['travel']:>3} {r['security']:>6.2f} "
              f"{r['raw_score']:>8.1f} "
              f"{adjusted[0.1]:>8.1f} {adjusted[0.3]:>8.1f} "
              f"{adjusted[0.5]:>8.1f} {adjusted[0.8]:>8.1f}")

    print()
    print("ORDERING (highest score first) per W:")
    for w in weights:
        ranked = sorted(rows, key=lambda r: r["raw_score"], reverse=True)
        order = " > ".join(f"#{r['id']}({r['kind'][0]})" for r in ranked)
        print(f"  W={w:.1f}: {order}")


def alt_formulas_table():
    """Show how different formula shapes would score the same targets."""
    print()
    print("=" * 90)
    print("ALTERNATIVE EARLY FORMULAS (source #0, same targets as scenario 1)")
    print("=" * 90)

    # Re-use scenario 1 targets via a quick rebuild
    planets = []
    def p(pid, owner, ships, prod, x, y):
        pl = SimpleNamespace(id=pid, owner=owner, ships=ships, production=prod,
                             x=x, y=y, radius=5.0)
        planets.append(pl)
        return pl

    src = p(0, 0, 80, 3, 40.0, 40.0)
    p(1, 0, 60, 2, 45.0, 55.0)
    p(2, 0, 50, 2, 30.0, 45.0)
    targets = [
        p(20, -1, 8,  3, 60.0, 55.0),
        p(21, -1, 12, 2, 100.0, 100.0),
        p(22, -1, 6,  4, 140.0, 130.0),
        p(30, 1,  30, 2, 85.0, 75.0),
        p(31, 1,  100,4, 150.0, 150.0),
        p(32, 1,  10, 1, 160.0, 120.0),
    ]
    p(40, 1, 40, 3, 155.0, 145.0)
    p(41, 1, 30, 2, 145.0, 130.0)

    gs = SimpleNamespace(
        player=0, turn=40, turns_remaining=460,
        angular_velocity=0.0, comet_planet_ids=set(),
        planets=planets,
        my_planets=[p for p in planets if p.owner == 0],
        enemy_planets=[p for p in planets if p.owner == 1],
        neutral_planets=[p for p in planets if p.owner == -1],
        my_fleets=[], enemy_fleets=[],
        planet_by_id={p.id: p for p in planets},
        orbiting_planet_ids=set(),
    )

    rows = []
    for t in targets:
        score, gross, travel = _score_target_isolated(t, src, 60, gs, "early",
                                                      _security_at(t.x, t.y, gs), 0)
        garrison_cost = t.ships + 1 + (t.production * travel if t.owner != -1 else 0)
        sec = _security_at(t.x, t.y, gs)
        rows.append((t, score, gross, garrison_cost, sec, travel))

    print(f"{'tgt':>4} {'kind':>8} {'secur':>6} {'raw':>9}"
          f" {'A_W=.3':>9} {'B_W=.3':>9} {'C_W=.3':>9} {'D_W=.3':>9}")
    print(f"{'':>4} {'':>8} {'':>6} {'':>9}"
          f" {'current':>9} {'asym':>9} {'neutral':>9} {'shape2':>9}")
    print("-" * 80)

    W = 0.3
    for t, score, gross, garrison_cost, sec, travel in rows:
        # A: current formula
        A = gross * ((1.0 - W) + W * sec) / max(1, garrison_cost)
        # B: asymmetric — only boost high security, never penalize low
        # gross *= 1 + W * max(0, sec - 0.5)
        B = gross * (1.0 + W * max(0.0, sec - 0.5)) / max(1, garrison_cost)
        # C: owner-conditional — apply only to neutral targets
        C_mult = ((1.0 - W) + W * sec) if t.owner == -1 else 1.0
        C = gross * C_mult / max(1, garrison_cost)
        # D: asymmetric with stronger boost, sec-0.5 amplified
        # gross *= 1 + W * 2 * (sec - 0.5)  centered at 0, amplified
        D_mult = 1.0 + W * 2.0 * (sec - 0.5)
        D = gross * max(0.0, D_mult) / max(1, garrison_cost)
        kind = ("neutral" if t.owner == -1 else "enemy")
        print(f"#{t.id:>3} {kind:>8} {sec:>6.2f} {score:>9.1f}"
              f" {A:>9.1f} {B:>9.1f} {C:>9.1f} {D:>9.1f}")

    print()
    print("ORDERING by each formula (W=0.3):")
    for label, fn in [
        ("current early multiplicative", lambda r: r[2] * ((1-W) + W*r[4]) / max(1, r[3])),
        ("asymmetric boost only",  lambda r: r[2] * (1 + W*max(0.0, r[4]-0.5)) / max(1, r[3])),
        ("owner-conditional (neutrals only)",
         lambda r: r[2] * (((1-W) + W*r[4]) if r[0].owner == -1 else 1.0) / max(1, r[3])),
        ("asymmetric centered (sec-0.5 amplified)",
         lambda r: r[2] * max(0.0, 1 + W*2*(r[4]-0.5)) / max(1, r[3])),
    ]:
        ranked = sorted(rows, key=fn, reverse=True)
        order = " > ".join(f"#{r[0].id}({'n' if r[0].owner==-1 else 'e'})" for r in ranked)
        print(f"  {label:<42s} {order}")


if __name__ == "__main__":
    synthetic_table()
    synthetic_table_late()
    alt_formulas_table()
