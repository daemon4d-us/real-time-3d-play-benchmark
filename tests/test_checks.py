import pytest

from rt3d_bench.checks import build_check
from rt3d_bench.core import Action, Snapshot


def snap(**kw) -> Snapshot:
    base = dict(
        tic=0, x=0.0, y=0.0, z=0.0, angle=0.0, health=100.0, armor=0.0, dead=False, kills=0,
        items=0, secrets=0, selected_weapon=2, weapons=(False,) * 10, shots_fired=0, objects={},
    )  # fmt: skip
    return Snapshot(**(base | kw))


def test_reach_box_and_point():
    box = build_check({"reach": {"box": [10, 10, 20, 20]}})
    assert not box.update(snap()) and box.update(snap(x=15, y=15))
    point = build_check({"reach": {"point": [100, 0], "radius": 10}})
    assert not point.update(snap(x=80)) and point.update(snap(x=95))


def test_pickup_tracks_the_object_nearest_the_authored_point():
    objs = {1: ("Clip", 0.0, 0.0), 2: ("Clip", 500.0, 0.0)}
    c = build_check({"pickup": {"object": "Clip", "near": [490, 0]}})
    c.bind(snap(objects=objs))
    assert not c.update(snap(objects={2: objs[2]}))  # the other clip was taken
    assert c.update(snap(objects={1: objs[1]}))


def test_pickup_rejects_a_missing_object():
    with pytest.raises(ValueError):
        build_check({"pickup": {"object": "Shotgun"}}).bind(snap())


def test_sequence_latches_steps_in_order():
    c = build_check({"sequence": [{"reach": {"box": [10, 0, 20, 5]}}, {"kills": {"min": 1}}]})
    c.bind(snap())
    assert not c.update(snap(kills=1))  # a kill before step 1 does not finish the task alone
    assert not c.update(snap(x=15))  # step 1 done
    assert c.update(snap(kills=1))  # step 2 done after leaving the box


def test_unknown_check_and_button_are_rejected():
    with pytest.raises(ValueError):
        build_check({"teleport": {}})
    with pytest.raises(ValueError):
        Action.of("jump")
