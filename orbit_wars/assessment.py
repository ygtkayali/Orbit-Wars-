import math
from dataclasses import dataclass

from .analysis import (
    _gather_threat_waves,
    _required_garrison,
    _target_security,
    effective_garrison,
    inbound_enemy_ships,
    inbound_friendly_ships,
    threat_info,
)
from .constants import (
    CHAIN_HALFLIFE,
    CRITICAL_PROD,
    EARLY_PROD_VALUE_EXP,
    DEFEND_ADVANTAGE_SCORE,
    FINISH_ADVANTAGE_SCORE,
    FINISH_AVAILABLE_RATIO,
    FINISH_PROD_SHARE,
    FINISH_SHIP_SHARE,
    HOLD_HALFLIFE,
    HOLD_HALFLIFE_EARLY,
    MAX_FLEET_SPEED,
    OPENING_END,
    OPENING_SAFE_END,
    PRESS_ADVANTAGE_SCORE,
    PROD_VALUE_EXP,
    REINFORCE_WINDOW,
    RETENTION_LATE,
    RETENTION_PROD_FACTOR,
    RETENTION_PROD_FACTOR_OPENING,
    RETENTION_PROD_FACTOR_SAFE,
    SECURITY_EXPONENT,
    SECURITY_HALFLIFE,
    VULN_REFERENCE,
)
from .enemy_memory import MEMORY_TURNS, enemy_memory_for
from .geometry import distance, intercept_travel_turns, orbit_position


@dataclass
class ThreatAssessment:
    planet_id:      int
    production:     int
    net_threat:     float   # ships still needed after friendly inbound
    enemy_eta:      int     # turns until first wave hits
    already_inbound: float  # friendly ships already en route
    is_critical:    bool    # high prod or last planet

@dataclass
class NeutralOpportunity:
    planet_id:       int
    production:      int
    garrison:        int
    my_eta:          float  # best intercept ETA from any of my planets
    enemy_eta:       float
    required_ships:  int    # estimated ships needed at the army-best arrival
    projected_garrison: int # estimated neutral/enemy-held garrison at army-best arrival
    best_source_id:  int | None
    viable_sources:  int
    posture:         str   # "race" | "claim" | "chain" | "defer"
    base_value:      float  # production value over remaining turns
    chain_value:     float  # nearby neutral production richness at arrival position (radius 25)
    cohesion_raw:    float  # ally influence fraction at arrival position (0–1)
    race_delta:      float  # our best ETA - enemy best ETA (negative = we arrive first)
    contested:       bool   # enemy reaches it before or at the same time
    nearest_my_dist: float
    score:           float

@dataclass
class EnemyOpportunity:
    planet_id:           int
    production:          int
    garrison:            int
    my_eta:              float  # best intercept ETA from any of my planets
    projected_garrison:  int    # garrison at our expected arrival
    vulnerability:       float  # 0-1, higher = more exposed right now
    reinforce_capacity:  float  # enemy ships that can arrive within REINFORCE_WINDOW turns
    hold_score:          float  # 0-1, how well we can hold it after capture
    recent_launch_ships: int
    turns_since_launch:  int | None
    launch_confidence:   float
    depleted:            bool
    exploit_type:        str    # "normal" | "sneak" | "snipe"
    exploit_mult:        float
    base_value:          float
    score:               float

@dataclass
class TempoReport:
    my_prod:            int
    enemy_prod:         int
    prod_delta:         int
    neutral_fraction:   float  # neutrals remaining / total non-comet planets
    prod_share:         float  # my_prod / (my_prod + enemy_prod)
    ship_share:         float  # my total ships / (my + enemy total ships)
    exchange_tempo:     float  # ship_share - prod_share: +ve = winning attrition, -ve = bleeding
    contested_neutrals: int    # neutrals where enemy ETA <= our ETA
    dominant_tempo:     str    # "production" | "exchange"
    prod_behind:        bool   # losing the production race
    exchange_behind:    bool   # losing ship attrition despite production

@dataclass
class SourceAssessment:
    planet_id:      int
    is_orbiting:    bool
    is_threatened:  bool
    is_exposed:     bool
    security:       float
    net_threat:     float
    enemy_eta:      int

@dataclass
class SituationReport:
    threats:          list   # list[ThreatAssessment], sorted soonest first
    neutral_opps:     list   # list[NeutralOpportunity], sorted by score desc
    enemy_opps:       list   # list[EnemyOpportunity], sorted by score desc
    sources:          list   # list[SourceAssessment], one per owned non-comet planet
    tempo:            TempoReport
    stage:            str    # "early" | "mid" | "late" — descriptive, derived from conditions
    total_net_threat: float
    critical_threats: int
    under_attack:     bool   # any planet facing imminent unmet threat
    mode:             str    # army-wide directive: "finish" | "press" | "defend" | "balanced"
    retention_mult:   float
    enemy_only:       bool
    prod_share:       float
    ship_share:       float
    available_ratio:  float
    advantage:        float
    growth_weight:    float
    defense_weight:   float
    attack_weight:    float
    support_weight:   float
    risk_tolerance:   float


def _best_eta(target, planets, gs) -> float:
    """Fastest intercept travel time from any planet in `planets` to `target`."""
    if not planets:
        return float("inf")
    return min(
        intercept_travel_turns(max(1, p.ships), p.x, p.y, target.id,
                               gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity)
        for p in planets
    )


def _best_source_eta(target, planets, gs):
    """Return (source_id, ETA) for the fastest source planet."""
    best_source_id = None
    best_eta = float("inf")
    for p in planets:
        eta = intercept_travel_turns(
            max(1, p.ships), p.x, p.y, target.id,
            gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity,
        )
        if eta < best_eta:
            best_source_id = p.id
            best_eta = eta
    return best_source_id, best_eta


def _neutral_projected_garrison(target, arrival_eta, gs) -> float:
    """Estimate neutral target strength when our army-best source arrives."""
    if arrival_eta == float("inf"):
        return float(target.ships)
    waves = _gather_threat_waves(
        target, gs.enemy_fleets, gs.planet_by_id,
        gs.orbiting_planet_ids, gs.angular_velocity,
    )
    if not waves:
        return float(target.ships)

    garrison = float(target.ships)
    enemy_captured = False
    prev_turn = 0
    for eta, ships in waves:
        if eta >= arrival_eta:
            break
        if enemy_captured:
            garrison += target.production * (eta - prev_turn)
        garrison -= ships
        if garrison < 0:
            enemy_captured = True
            garrison = -garrison
        prev_turn = eta
    if enemy_captured:
        garrison += target.production * (arrival_eta - prev_turn)
    return max(0.0, garrison)


def _neutral_posture(contested, race_delta, chain_value, base_value, cohesion_raw) -> str:
    if contested:
        return "race" if race_delta <= 5 else "defer"
    if chain_value > base_value * 0.20 and cohesion_raw >= 0.50:
        return "chain"
    return "claim"


def _enemy_exploit_type(target, memory, vulnerability, hold_score) -> str:
    if memory is None:
        return "normal"
    recently_spent = (
        memory.turns_since_launch is not None
        and memory.turns_since_launch <= MEMORY_TURNS
        and memory.launch_confidence >= 0.35
    )
    valuable = target.production >= CRITICAL_PROD
    if recently_spent and memory.depleted and vulnerability >= 0.45:
        return "sneak"
    if valuable and vulnerability >= 0.55 and hold_score >= 0.45:
        return "snipe"
    return "normal"


def _enemy_exploit_mult(exploit_type, memory, vulnerability) -> float:
    if exploit_type == "sneak" and memory is not None:
        freshness = 1.0
        if memory.turns_since_launch is not None:
            freshness = max(0.0, 1.0 - memory.turns_since_launch / (MEMORY_TURNS + 1))
        return 1.0 + 0.45 * memory.launch_confidence * freshness * vulnerability
    if exploit_type == "snipe":
        return 1.15
    return 1.0


def assess_threats(gs) -> list:
    result = []
    for planet in gs.my_planets:
        tl, enemy_eta = threat_info(planet, gs.enemy_fleets, gs.planet_by_id,
                                    gs.orbiting_planet_ids, gs.angular_velocity)
        if tl <= 0:
            continue
        already = inbound_friendly_ships(planet.id, gs.my_fleets, gs.planet_by_id,
                                         gs.orbiting_planet_ids, gs.angular_velocity)
        net = tl - already
        if net <= 0:
            continue
        result.append(ThreatAssessment(
            planet_id=planet.id,
            production=planet.production,
            net_threat=net,
            enemy_eta=int(enemy_eta) if enemy_eta != float("inf") else 9999,
            already_inbound=already,
            is_critical=(planet.production >= CRITICAL_PROD or len(gs.my_planets) == 1),
        ))
    result.sort(key=lambda t: (t.enemy_eta, -t.net_threat))
    return result


def assess_neutral_opportunities(gs) -> list:
    result = []
    for target in gs.neutral_planets:
        best_source_id, my_eta = _best_source_eta(target, gs.my_planets, gs)
        enemy_eta = _best_eta(target, gs.enemy_planets, gs)

        base_value = target.production ** EARLY_PROD_VALUE_EXP * gs.turns_remaining
        race_delta = my_eta - enemy_eta
        contested  = (enemy_eta <= my_eta)

        # Sample arrival position; use current position if unreachable
        sample_base = my_eta if my_eta < float("inf") else 0.0
        is_target_orbiting = target.id in gs.orbiting_planet_ids and gs.angular_velocity != 0.0
        sample_turns = [sample_base, sample_base + 10, sample_base + 20] if is_target_orbiting else [sample_base]

        # Cohesion: average over sampled arrival positions
        cohesion_vals = []
        for t in sample_turns:
            px, py = _sample_target_pos(target, t, gs)
            cohesion_vals.append(_cohesion_raw_at(px, py, gs, t))
        cohesion_raw = sum(cohesion_vals) / len(cohesion_vals)

        # Chain value at primary arrival position (radius 25)
        tx, ty = _sample_target_pos(target, sample_base, gs)
        chain_value = _chain_value_at(tx, ty, target.id, gs, sample_base)

        race_bonus    = 1.2 if race_delta < -5 else (0.7 if contested else 1.0)
        dist_discount = math.exp(-my_eta / HOLD_HALFLIFE_EARLY) if my_eta < float("inf") else 0.0
        nearest_my_dist = min(
            (distance(p.x, p.y, target.x, target.y) for p in gs.my_planets),
            default=float("inf"),
        )
        projected_garrison = _neutral_projected_garrison(target, sample_base, gs)
        required_ships = math.ceil(projected_garrison + 1)
        viable_sources = sum(1 for p in gs.my_planets if p.ships >= required_ships)
        posture = _neutral_posture(contested, race_delta, chain_value, base_value, cohesion_raw)

        score = (base_value + chain_value) * dist_discount * race_bonus * cohesion_raw / max(1, target.ships + 1)

        result.append(NeutralOpportunity(
            planet_id=target.id,
            production=target.production,
            garrison=target.ships,
            my_eta=my_eta,
            enemy_eta=enemy_eta,
            required_ships=required_ships,
            projected_garrison=int(projected_garrison),
            best_source_id=best_source_id,
            viable_sources=viable_sources,
            posture=posture,
            base_value=base_value,
            chain_value=chain_value,
            cohesion_raw=cohesion_raw,
            race_delta=race_delta,
            contested=contested,
            nearest_my_dist=nearest_my_dist,
            score=score,
        ))
    result.sort(key=lambda o: o.score, reverse=True)
    return result


def assess_enemy_opportunities(gs) -> list:
    result = []
    for target in gs.enemy_planets:
        my_eta = _best_eta(target, gs.my_planets, gs)

        reinforce_capacity = sum(
            p.ships for p in gs.enemy_planets
            if p.id != target.id
            and distance(p.x, p.y, target.x, target.y) / MAX_FLEET_SPEED <= REINFORCE_WINDOW
        ) + inbound_enemy_ships(target.id, gs.enemy_fleets, gs.planet_by_id,
                                gs.orbiting_planet_ids, gs.angular_velocity)

        vulnerability       = 1.0 / (1.0 + reinforce_capacity / max(1.0, VULN_REFERENCE))
        hold_score          = _target_security(target, gs)
        projected_garrison  = int(effective_garrison(target, int(my_eta))) if my_eta < float("inf") else target.ships
        base_value          = target.production ** PROD_VALUE_EXP * max(0.0, gs.turns_remaining - my_eta)
        dist_discount       = math.exp(-my_eta / HOLD_HALFLIFE) if my_eta < float("inf") else 0.0
        memory              = enemy_memory_for(target.id)
        recent_launch_ships = memory.recent_launch_ships if memory is not None else 0
        turns_since_launch  = memory.turns_since_launch if memory is not None else None
        launch_confidence   = memory.launch_confidence if memory is not None else 0.0
        depleted            = memory.depleted if memory is not None else False
        exploit_type        = _enemy_exploit_type(target, memory, vulnerability, hold_score)
        exploit_mult        = _enemy_exploit_mult(exploit_type, memory, vulnerability)

        score = base_value * vulnerability * (hold_score ** SECURITY_EXPONENT) * dist_discount * exploit_mult

        result.append(EnemyOpportunity(
            planet_id=target.id,
            production=target.production,
            garrison=target.ships,
            my_eta=my_eta,
            projected_garrison=projected_garrison,
            vulnerability=vulnerability,
            reinforce_capacity=reinforce_capacity,
            hold_score=hold_score,
            recent_launch_ships=recent_launch_ships,
            turns_since_launch=turns_since_launch,
            launch_confidence=launch_confidence,
            depleted=depleted,
            exploit_type=exploit_type,
            exploit_mult=exploit_mult,
            base_value=base_value,
            score=score,
        ))
    result.sort(key=lambda o: o.score, reverse=True)
    return result


def assess_tempo(gs) -> TempoReport:
    my_prod    = sum(p.production for p in gs.my_planets)
    enemy_prod = sum(p.production for p in gs.enemy_planets)
    prod_share = my_prod / max(1, my_prod + enemy_prod)

    my_ships    = sum(p.ships for p in gs.my_planets) + sum(f.ships for f in gs.my_fleets)
    enemy_ships = sum(p.ships for p in gs.enemy_planets) + sum(f.ships for f in gs.enemy_fleets)
    ship_share  = my_ships / max(1, my_ships + enemy_ships)

    # positive = we have more ships than production justifies (winning exchanges)
    # negative = we're bleeding ships faster than we produce them
    exchange_tempo = ship_share - prod_share

    total_non_comet = len([p for p in gs.planets if p.id not in gs.comet_planet_ids])
    neutral_fraction = len(gs.neutral_planets) / max(1, total_non_comet)

    contested = sum(
        1 for t in gs.neutral_planets
        if _best_eta(t, gs.enemy_planets, gs) <= _best_eta(t, gs.my_planets, gs)
    )

    dominant_tempo = "exchange" if neutral_fraction < 0.25 else "production"

    return TempoReport(
        my_prod=my_prod,
        enemy_prod=enemy_prod,
        prod_delta=my_prod - enemy_prod,
        neutral_fraction=neutral_fraction,
        prod_share=prod_share,
        ship_share=ship_share,
        exchange_tempo=exchange_tempo,
        contested_neutrals=contested,
        dominant_tempo=dominant_tempo,
        prod_behind=(prod_share < 0.45 and neutral_fraction > 0.10),
        exchange_behind=(exchange_tempo < -0.05),
    )


def _army_available_attack_ships(gs) -> float:
    total = 0.0
    if gs.turn < OPENING_SAFE_END:
        prod_factor = RETENTION_PROD_FACTOR_SAFE
    elif gs.turn < OPENING_END:
        prod_factor = RETENTION_PROD_FACTOR_OPENING
    else:
        prod_factor = RETENTION_PROD_FACTOR
    for planet in gs.my_planets:
        required = _required_garrison(
            planet, gs.enemy_fleets, gs.planet_by_id,
            gs.orbiting_planet_ids, gs.angular_velocity,
        )
        already = inbound_friendly_ships(
            planet.id, gs.my_fleets, gs.planet_by_id,
            gs.orbiting_planet_ids, gs.angular_velocity,
        )
        enemy_inbound = inbound_enemy_ships(
            planet.id, gs.enemy_fleets, gs.planet_by_id,
            gs.orbiting_planet_ids, gs.angular_velocity,
        )
        threat_reserve = max(required, enemy_inbound) - already
        reserve = max(RETENTION_LATE, planet.production * prod_factor, threat_reserve)
        total += max(0.0, planet.ships - reserve)
    return total


def _directive_fields(gs, tempo: TempoReport, total_net_threat: float) -> dict:
    enemy_ships = sum(p.ships for p in gs.enemy_planets) + sum(f.ships for f in gs.enemy_fleets)
    total_planets = len(gs.my_planets) + len(gs.enemy_planets)
    planet_share = len(gs.my_planets) / max(1, total_planets)
    available_ratio = _army_available_attack_ships(gs) / max(1, enemy_ships)
    available_score = min(1.0, available_ratio / 1.5)
    advantage = (
        0.40 * tempo.prod_share
        + 0.25 * tempo.ship_share
        + 0.20 * available_score
        + 0.15 * planet_share
    )
    defense_pressure = min(1.0, total_net_threat / 80.0)
    growth_pressure = min(1.0, tempo.neutral_fraction)
    if tempo.prod_behind:
        growth_pressure = max(growth_pressure, 0.75)
    support_weight = 0.35 + 0.45 * defense_pressure
    winning = tempo.prod_share >= FINISH_PROD_SHARE and (
        tempo.ship_share >= FINISH_SHIP_SHARE or available_ratio >= FINISH_AVAILABLE_RATIO
    )

    if winning or advantage >= FINISH_ADVANTAGE_SCORE:
        mode = "finish"
        retention_mult = 0.45
        enemy_only = True
        growth_weight = growth_pressure * 0.25
        defense_weight = defense_pressure
        attack_weight = 1.0
        risk_tolerance = 0.85
    elif advantage >= PRESS_ADVANTAGE_SCORE:
        mode = "press"
        retention_mult = 0.7
        enemy_only = False
        growth_weight = growth_pressure * 0.6
        defense_weight = defense_pressure
        attack_weight = 0.8
        risk_tolerance = 0.65
    elif advantage <= DEFEND_ADVANTAGE_SCORE:
        mode = "defend"
        retention_mult = 1.5
        enemy_only = True
        growth_weight = growth_pressure * 0.7
        defense_weight = max(0.6, defense_pressure)
        attack_weight = 0.25
        risk_tolerance = 0.25
    else:
        mode = "balanced"
        retention_mult = 1.0
        enemy_only = False
        growth_weight = growth_pressure
        defense_weight = defense_pressure
        attack_weight = 0.55
        risk_tolerance = 0.45

    return {
        "mode": mode,
        "retention_mult": retention_mult,
        "enemy_only": enemy_only,
        "prod_share": tempo.prod_share,
        "ship_share": tempo.ship_share,
        "available_ratio": available_ratio,
        "advantage": advantage,
        "growth_weight": growth_weight,
        "defense_weight": defense_weight,
        "attack_weight": attack_weight,
        "support_weight": support_weight,
        "risk_tolerance": risk_tolerance,
    }


def assess_sources(gs, threats=None) -> list:
    if threats is None:
        threats = assess_threats(gs)
    threat_by_planet = {th.planet_id: th for th in threats}
    result = []
    for planet in gs.my_planets:
        threat = threat_by_planet.get(planet.id)
        security = _target_security(planet, gs)
        is_orbiting = planet.id in gs.orbiting_planet_ids
        result.append(SourceAssessment(
            planet_id=planet.id,
            is_orbiting=is_orbiting,
            is_threatened=threat is not None,
            is_exposed=is_orbiting and security < 0.45,
            security=security,
            net_threat=threat.net_threat if threat is not None else 0.0,
            enemy_eta=threat.enemy_eta if threat is not None else 9999,
        ))
    return result


def _stage_from_tempo(tempo: TempoReport) -> str:
    """Stage as a descriptive label derived from map and production conditions."""
    if tempo.neutral_fraction < 0.12 or (tempo.prod_share >= 0.60 and tempo.neutral_fraction < 0.35):
        return "late"
    if tempo.neutral_fraction > 0.45 and tempo.prod_share < 0.55:
        return "early"
    return "mid"


def assess_situation(gs) -> SituationReport:
    threats      = assess_threats(gs)
    neutral_opps = assess_neutral_opportunities(gs)
    enemy_opps   = assess_enemy_opportunities(gs)
    sources      = assess_sources(gs, threats)
    tempo        = assess_tempo(gs)
    stage        = _stage_from_tempo(tempo)
    total_net_threat = sum(t.net_threat for t in threats)
    directive = _directive_fields(gs, tempo, total_net_threat)
    return SituationReport(
        threats=threats,
        neutral_opps=neutral_opps,
        enemy_opps=enemy_opps,
        sources=sources,
        tempo=tempo,
        stage=stage,
        total_net_threat=total_net_threat,
        critical_threats=sum(1 for t in threats if t.is_critical),
        under_attack=bool(threats),
        **directive,
    )


def _sample_target_pos(target, eta, gs):
    """(x, y) of target at turn eta — orbiting targets are projected forward, static use current."""
    return _planet_pos_at(target, eta, gs)


def _planet_pos_at(planet, eta, gs):
    """Future-aware planet position; static planets remain at current position."""
    if gs.angular_velocity == 0.0:
        return planet.x, planet.y
    return orbit_position(planet.id, gs.planet_by_id, gs.orbiting_planet_ids, gs.angular_velocity, eta)


def _cohesion_raw_at(x, y, gs, eta=0.0):
    """Ally influence fraction at (x, y), weighted by production and ships.
    Returns 0–1: 1.0 = fully ally-dominated, 0.0 = fully enemy-dominated."""
    ally_w = 0.0
    for p in gs.my_planets:
        px, py = _planet_pos_at(p, eta, gs)
        ally_w += (p.production + 0.05 * p.ships) * math.exp(-distance(px, py, x, y) / SECURITY_HALFLIFE)
    enemy_w = 0.0
    for p in gs.enemy_planets:
        px, py = _planet_pos_at(p, eta, gs)
        enemy_w += (p.production + 0.05 * p.ships) * math.exp(-distance(px, py, x, y) / SECURITY_HALFLIFE)
    total = ally_w + enemy_w
    return ally_w / total if total > 1e-9 else 0.5


def _chain_value_at(x, y, target_id, gs, eta=0.0):
    """Weighted neutral production reachable from (x, y), excluding the captured target itself."""
    value = 0.0
    for p in gs.neutral_planets:
        if p.id == target_id:
            continue
        px, py = _planet_pos_at(p, eta, gs)
        value += p.production * math.exp(-distance(x, y, px, py) / CHAIN_HALFLIFE)
    return value
