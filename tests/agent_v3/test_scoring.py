"""Source-independent scoring contract tests."""

import math
from dataclasses import dataclass

from agent_v3.scoring import ObjectiveKind, StageWeights, score, urgency, value


@dataclass(frozen=True)
class FakeObj:
    kind: ObjectiveKind
    target_id: int = 1
    production: int = 3
    is_enemy_owned: bool = False
    deadline: float = 20.0
    downstream_value: float = 0.0


def test_capture_value_grows_with_production():
    w = StageWeights()
    low = value(FakeObj(ObjectiveKind.CAPTURE, production=1), w, turns_remaining=200)
    high = value(FakeObj(ObjectiveKind.CAPTURE, production=8), w, turns_remaining=200)
    assert high > low * 4   # prod_exp 1.2 -> 8^1.2 / 1^1.2 ~ 12x


def test_capture_value_zero_when_game_is_over():
    w = StageWeights()
    obj = FakeObj(ObjectiveKind.CAPTURE, deadline=math.inf)
    assert value(obj, w, turns_remaining=0) == 0.0


def test_enemy_capture_outscores_neutral_capture_same_planet():
    w = StageWeights()
    neutral = FakeObj(ObjectiveKind.CAPTURE, production=4, is_enemy_owned=False)
    enemy = FakeObj(ObjectiveKind.CAPTURE, production=4, is_enemy_owned=True)
    assert value(enemy, w, 200) > value(neutral, w, 200)


def test_defend_urgency_spikes_with_short_deadline():
    w = StageWeights()
    near = FakeObj(ObjectiveKind.DEFEND, deadline=1)
    far = FakeObj(ObjectiveKind.DEFEND, deadline=20)
    assert urgency(near, w) > urgency(far, w)
    assert urgency(near, w) > 1.0   # near-deadline defend is hot


def test_capture_urgency_decays_to_floor_for_long_deadlines():
    w = StageWeights(deadline_horizon=25, urgency_floor=0.6)
    soon = FakeObj(ObjectiveKind.CAPTURE, deadline=1)
    later = FakeObj(ObjectiveKind.CAPTURE, deadline=25)
    way_later = FakeObj(ObjectiveKind.CAPTURE, deadline=100)
    assert urgency(soon, w) > urgency(later, w)
    assert math.isclose(urgency(later, w), 0.6)
    assert math.isclose(urgency(way_later, w), 0.6)


def test_score_is_value_times_urgency():
    w = StageWeights()
    obj = FakeObj(ObjectiveKind.CAPTURE, production=3, deadline=10)
    assert math.isclose(
        score(obj, w, turns_remaining=200),
        value(obj, w, 200) * urgency(obj, w),
    )


def test_reinforce_uses_downstream_value():
    w = StageWeights(reinforce_value_share=0.5)
    obj = FakeObj(ObjectiveKind.REINFORCE, downstream_value=1000.0, deadline=math.inf)
    assert math.isclose(value(obj, w, 200), 500.0)
